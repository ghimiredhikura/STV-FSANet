"""Build a local public-source FSAV dataset from videos and annotations."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from fsav.annotations import LABEL_IDS, LABELS, SOURCES, VideoFiles, read_annotations
from tvafs_net.data.sampling import select_sample_indexes


CONTEXTS = {32: 3.2, 64: 6.4, 96: 9.6}
SPLITS = ("train", "val", "test")
TARGET_FPS = 10
MIN_OBSERVATIONS = 5
SAMPLE_SOURCES = ("firesense", "furg")
SAMPLE_PER_CLASS = 3


def windows(observations, fps, context):
    size = max(1, round(fps * CONTEXTS[context]))
    last_start = max(0, len(observations) - size)
    for start in sorted({0, last_start // 2, last_start}):
        window = observations[start : start + size]
        frame_indices = [observation[0] for observation in window]
        selected = select_sample_indexes(len(window), frame_indices, fps, "target_fps", 1, TARGET_FPS)
        if len(selected) >= MIN_OBSERVATIONS:
            yield [window[index] for index in selected[-context:]]


def plan_videos(records, context):
    for record, path in records:
        samples = []
        fps = record["video_info"]["fps"]
        source = record["source"]
        video = record["video"]
        for track in record["tracks"]:
            for index, window in enumerate(windows(track["observations"], fps, context)):
                key = f"{source}/{video}/{track['track_id']}/{index}"
                sample_id = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
                samples.append((sample_id, track["track_id"], track["label"], window))
        if samples:
            yield record, path, samples


def assign_splits(records, seed):
    # Each source video stays in one split. Group byte-identical copies even
    # if two providers list the same file under different names.
    hashes = {record["sha256"] for record, _ in records}
    ordered = sorted(hashes, key=lambda digest: hashlib.sha256(f"{seed}:{digest}".encode()).digest())
    n = len(ordered)
    if n < 3:
        raise ValueError("at least three distinct verified videos are required")
    n_val = min(n - 2, max(1, round(n * 0.15)))
    n_test = min(n - n_val - 1, max(1, round(n * 0.20)))
    cut = n - n_val - n_test
    return dict(zip(ordered, ["train"] * cut + ["val"] * n_val + ["test"] * n_test))


def select_sample(plans, splits):
    """Balance the example across labels while favoring different source clips."""
    candidates = defaultdict(dict)
    for record, _, samples in plans:
        digest = record["sha256"]
        for sample_id, track_id, label, observations in samples:
            key = digest, track_id
            rank = abs(len(observations) - 12), sample_id
            group = candidates[splits[digest], label]
            if key not in group or rank < group[key]:
                group[key] = rank

    selected = set()
    usage = Counter()
    for split in SPLITS:
        for label in LABELS:
            group = candidates[split, label]
            if len(group) < SAMPLE_PER_CLASS:
                raise ValueError(f"{split} needs at least {SAMPLE_PER_CLASS} parent tracks labeled {label}")
            remaining = list(group)
            for _ in range(SAMPLE_PER_CLASS):
                key = min(remaining, key=lambda track: (usage[track[0]], group[track]))
                remaining.remove(key)
                usage[key[0]] += 1
                selected.add(group[key][1])

    for record, path, samples in plans:
        kept = [sample for sample in samples if sample[0] in selected]
        if kept:
            yield record, path, kept


def write_video(job):
    import cv2
    import numpy as np

    from tvafs_net.data.crops import crop_with_context, resize_crop

    record, path, samples, split, origin, image_samples = job
    if not image_samples:
        import torch
    info = record["video_info"]
    cv2.setNumThreads(1)
    # Read each source frame only once, even if several tracklets request it.
    needs = defaultdict(set)
    for _, track_id, _, observations in samples:
        for frame, *box in observations:
            needs[frame].add((track_id, tuple(box)))

    crops = {}
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"could not open {path}")
        actual_fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isclose(actual_fps, info["fps"], rel_tol=0.005, abs_tol=0.05):
            raise ValueError(f"{path}: decoded fps {actual_fps:g} differs from annotation fps {info['fps']:g}")
        for index in range(max(needs) + 1):
            if index not in needs:
                if not capture.grab():
                    raise ValueError(f"{path}: could not advance through frame {index}")
                continue
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError(f"{path}: could not decode frame {index}")
            if frame.shape[:2] != (info["height"], info["width"]):
                raise ValueError(f"{path}: decoded image size differs from annotation at frame {index}")
            for track_id, box in needs[index]:
                crop = crop_with_context(frame, box, context_ratio=0.0)
                if crop is None:
                    raise ValueError(f"{path}: empty crop for track {track_id}, frame {index}")
                crops[index, track_id, box] = resize_crop(crop)
    finally:
        capture.release()

    rows = []
    for sample_id, track_id, label, observations in samples:
        images = np.stack([crops[index, track_id, tuple(box)] for index, *box in observations])
        row = {
            "sample_id": sample_id,
            "split": split,
            "dataset_name": record["source"],
            "video": record["video"],
            "source_video_sha256": record["sha256"],
            "track_id": track_id,
            "label_name": label,
            "label_id": LABEL_IDS[label],
            "video_info": info,
            "frame_indices": [entry[0] for entry in observations],
            "orig_bboxes_xyxy": [entry[1:] for entry in observations],
        }
        if image_samples:
            rows.append(write_image_sample(origin, row, images))
        else:
            cache_path = Path("crops") / split / f"{sample_id}.pt"
            torch.save({"images_uint8": torch.from_numpy(images)}, origin / cache_path)
            rows.append({**row, "cache_path": f"../{cache_path.as_posix()}"})
    return split, rows


def write_image_sample(origin, row, images):
    from PIL import Image

    sample_path = Path("tracklets") / row["split"] / row["sample_id"]
    frames = origin / sample_path / "frames"
    frames.mkdir(parents=True)
    frame_files = []
    for index, image in enumerate(images):
        name = f"{index:06d}.png"
        Image.fromarray(image.transpose(1, 2, 0)).save(frames / name)
        frame_files.append(f"frames/{name}")
    meta_path = sample_path / "meta.json"
    metadata = {**row, "frame_files": frame_files}
    (origin / meta_path).write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    identification = {key: value for key, value in row.items() if key not in ("frame_indices", "orig_bboxes_xyxy", "video_info")}
    return {**identification, "meta_path": f"../{meta_path.as_posix()}"}


def write_dataset(output, plans, splits, summary, workers, image_samples=False):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        origin = Path(temp) / "dataset"
        if not image_samples:
            for split in SPLITS:
                (origin / "crops" / split).mkdir(parents=True)
        (origin / "manifests").mkdir(parents=True)
        jobs = (
            (record, path, samples, splits[record["sha256"]], origin, image_samples)
            for record, path, samples in plans
        )
        with ExitStack() as stack:
            files = {
                split: stack.enter_context((origin / "manifests" / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n"))
                for split in SPLITS
            }
            if workers > 1:
                executor = stack.enter_context(ProcessPoolExecutor(max_workers=workers))
                results = executor.map(write_video, jobs)
            else:
                results = map(write_video, jobs)
            for count, (split, rows) in enumerate(results, 1):
                for row in rows:
                    files[split].write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                if count % 10 == 0 or count == len(plans):
                    print(f"Built {count}/{len(plans)} videos", flush=True)
        (origin / "build.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
        origin.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-root", type=Path, required=True, help="Contains a subdirectory for each source ID.")
    parser.add_argument("--annotations", type=Path, default=Path("annotations"), help="Directory of compressed JSONL files.")
    parser.add_argument("--output", type=Path, help="New output directory. Default: data/fsav-<context>.")
    parser.add_argument("--context", type=int, choices=CONTEXTS, default=32)
    parser.add_argument("--source", choices=SOURCES, action="append", help="Select a source. Repeat to select multiple.")
    parser.add_argument("--sample", action="store_true", help="Make a 27-tracklet PNG sample from FIRESENSE and Furg.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1, help="Number of source videos decoded concurrently.")
    parser.add_argument("--allow-missing", action="store_true", help="Omit absent videos and record their names. Reject mismatched files.")
    parser.add_argument("--verify-only", action="store_true", help="Check video SHA-256, eligibility and splits without decoding or writing crops.")
    args = parser.parse_args()
    output = (args.output or Path("sample" if args.sample else f"data/fsav-{args.context}")).resolve()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.sample and args.source:
        parser.error("--sample uses the FIRESENSE and Furg sources")
    if not args.verify_only and output.exists():
        parser.error(f"output already exists: {output}; choose an empty destination path")

    records = []
    issues = []
    missing = []
    sources = SAMPLE_SOURCES if args.sample else tuple(source for source in SOURCES if not args.source or source in args.source)
    try:
        for source in sources:
            paths = VideoFiles(args.video_root / source)
            print(f"Checking {source} video files", flush=True)
            for record in read_annotations(args.annotations / f"{source}.jsonl.gz", source):
                try:
                    records.append((record, paths.find(record)))
                except FileNotFoundError as exc:
                    name = f"{source}/{record['video']}"
                    if args.allow_missing:
                        missing.append(name)
                    else:
                        issues.append(f"{name}: {exc}")
                except ValueError as exc:
                    issues.append(f"{source}/{record['video']}: {exc}")
        if issues:
            examples = "\n".join(issues[:12])
            raise ValueError(f"{len(issues)} video files could not be verified. First issues:\n{examples}")
        plans = list(plan_videos(records, args.context))
        splits = assign_splits(records, args.seed)
        if args.sample:
            plans = list(select_sample(plans, splits))
        labels = {split: Counter() for split in SPLITS}
        video_counts = Counter()
        for record, _, samples in plans:
            split = splits[record["sha256"]]
            video_counts[split] += 1
            labels[split].update(label for _, _, label, _ in samples)
        for split in SPLITS:
            if not video_counts[split]:
                raise ValueError(f"{split} has no eligible tracklets; select more videos or change the split seed")
        summary = {
            "context_observations": args.context,
            "window_seconds": CONTEXTS[args.context],
            "target_fps": TARGET_FPS,
            "minimum_observations": MIN_OBSERVATIONS,
            "seed": args.seed,
            "format": "png" if args.sample else "tensor_cache",
            "sources": list(sources),
            "verified_source_videos": len(records),
            "missing_videos": missing,
            "video_counts": dict(video_counts),
            "tracklet_counts": {split: {label: labels[split][label] for label in LABELS} for split in SPLITS},
        }
        print(json.dumps(summary, indent=2), flush=True)
        if not args.verify_only:
            write_dataset(output, plans, splits, summary, args.workers, image_samples=args.sample)
            print(f"Dataset written to {output}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"FSAV build failed. {exc}\n")


if __name__ == "__main__":
    main()
