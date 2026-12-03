"""Run track-level verification on a video and write decisions as JSON Lines."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch

from fsav.annotations import LABELS
from tvafs_net.inference.online_verifier import OnlineTemporalVerifier
from tvafs_net.inference.tracking import Detection, SimpleIoUTracker
from tvafs_net.models.tvafs_net import DualBranchGRUVerifier
from tvafs_net.utils.misc import load_config


def read_detections(stream):
    last = -1
    for number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            index = row["frame_index"]
            if type(index) is not int or index <= last:
                raise ValueError("frame_index must be an increasing nonnegative integer")
            detections = [
                make_detection(row["bbox_xyxy"], row["confidence"], LABELS.index(row["label"]))
                for row in row["detections"]
            ]
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Detections line {number}: {exc}") from exc
        last = index
        yield index, detections


def make_detection(box, confidence, class_id):
    x1, y1, x2, y2 = map(float, box)
    if (
        not all(math.isfinite(v) for v in (x1, y1, x2, y2))
        or not x1 < x2
        or not y1 < y2
        or not 0 <= float(confidence) <= 1
        or class_id not in (0, 1)
    ):
        raise ValueError("expected a valid xyxy box, confidence in [0,1] and a fire or smoke candidate")
    return Detection([x1, y1, x2, y2], float(confidence), class_id, LABELS[class_id])


def load_detector(weights, fire_id, smoke_id, device):
    if not weights.is_file():
        raise FileNotFoundError(f"Detector weights not found: {weights}")
    from ultralytics import YOLO

    model = YOLO(str(weights), task="detect")
    mapping = {fire_id: 0, smoke_id: 1}
    if any(class_id not in model.names for class_id in mapping):
        raise ValueError(f"Class mapping {fire_id}, {smoke_id} is incompatible with {model.names}")

    def detect(frame):
        result = model.predict(frame, classes=list(mapping), device=device, verbose=False)[0]
        boxes = result.boxes
        return [
            make_detection(box, conf, mapping[int(class_id)])
            for box, conf, class_id in zip(
                boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist(),
            )
        ]

    return detect


def video_decisions(args, cfg, verifier):
    tracker = SimpleIoUTracker(association_mode=args.association_mode)
    sampled_at = {}
    detect = None
    if args.detector_weights:
        if args.fire_class_id == args.smoke_class_id:
            raise ValueError("Choose distinct detector class IDs for fire and smoke.")
        detect = load_detector(args.detector_weights, args.fire_class_id, args.smoke_class_id, verifier.device)
    target_fps = float(cfg.get("inference", {}).get("target_fps", 10))
    if not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError("Inference target_fps must be positive and finite.")

    capture = cv2.VideoCapture(str(args.video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Could not open video or determine its frame rate: {args.video}")
        with ExitStack() as stack:
            by_frame = iter(())
            if args.detections:
                raw = stack.enter_context(args.detections.open(encoding="utf-8"))
                by_frame = read_detections(raw)
            next_row = next(by_frame, None)
            index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if detect:
                    candidates = detect(frame)
                elif next_row is not None and next_row[0] == index:
                    candidates = next_row[1]
                    next_row = next(by_frame, None)
                else:
                    candidates = []
                height, width = frame.shape[:2]
                valid = [
                    det for det in candidates
                    if det.bbox[0] < width and det.bbox[1] < height
                    and det.bbox[2] > 0 and det.bbox[3] > 0
                ]
                state = tracker.update(valid, index)
                for track in state["finished_tracks"]:
                    sampled_at.pop(track.track_id, None)
                    verifier.forget([track.track_id])
                timestamp = index / fps
                due = []
                for match in state["matched"]:
                    track = match["track"]
                    if timestamp - sampled_at.get(track.track_id, -math.inf) + 1e-9 >= 1 / target_fps:
                        due.append((track.track_id, track.bbox))
                        sampled_at[track.track_id] = timestamp
                probabilities = verifier.update(frame, index, fps, due)
                for track_id, bbox in due:
                    if track_id in probabilities:
                        probs = probabilities[track_id]
                        best = max(range(len(LABELS)), key=probs.__getitem__)
                        yield {
                            "frame_index": index,
                            "timestamp_sec": timestamp,
                            "track_id": track_id,
                            "bbox_xyxy": bbox,
                            "label": LABELS[best],
                            "probabilities": dict(zip(LABELS, probs)),
                        }
                index += 1
            if not index:
                raise ValueError(f"No frames could be decoded from {args.video}")
            if next_row is not None:
                raise ValueError(f"Detections reference frame {next_row[0]}, beyond the end of the decoded video.")
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/ctx32.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True, help="STV-FSANet verifier checkpoint.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--association-mode", choices=("class-aware", "class-agnostic"), default="class-aware")
    candidates = parser.add_mutually_exclusive_group(required=True)
    candidates.add_argument("--detections", type=Path, help="Detector-agnostic candidate JSONL.")
    candidates.add_argument("--detector-weights", type=Path, help="Ultralytics fire/smoke detector checkpoint.")
    parser.add_argument("--fire-class-id", type=int, default=0)
    parser.add_argument("--smoke-class-id", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        cfg = load_config(args.config)
        if cfg["model"]["num_classes"] != len(LABELS):
            raise ValueError("The verifier must use the three FSAV classes.")
        model = DualBranchGRUVerifier(**{**cfg["model"], "pretrained_backbone": False})
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        verifier = OnlineTemporalVerifier(
            model, args.device, minimum=cfg["inference"]["min_track_len"],
            geometry_window=cfg["train"]["geom_k_window"], image_size=cfg["train"]["image_size"],
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as temp:
            staging = Path(temp) / "predictions.jsonl"
            count = 0
            with staging.open("w", encoding="utf-8") as stream:
                for row in video_decisions(args, cfg, verifier):
                    stream.write(json.dumps(row) + "\n")
                    count += 1
            staging.rename(args.output)
        print(f"Wrote {count} track decisions to {args.output}")
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"Inference failed. {exc}\n")


if __name__ == "__main__":
    main()
