from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple


def xyxy_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


@dataclass
class Detection:
    bbox: List[float]
    conf: float
    cls_id: int
    cls_name: str


@dataclass
class Track:
    track_id: int
    bbox: List[float]
    detector_cls_id: int
    detector_cls_name: str
    last_conf: float
    start_frame: int
    last_frame: int
    hits: int = 1
    misses: int = 0
    class_counts: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.class_counts:
            self.class_counts = {self.detector_cls_name: 1}

    def update(self, det: Detection, frame_index: int) -> None:
        self.bbox = [float(v) for v in det.bbox]
        self.detector_cls_id = int(det.cls_id)
        self.detector_cls_name = det.cls_name
        self.last_conf = float(det.conf)
        self.last_frame = int(frame_index)
        self.hits += 1
        self.misses = 0
        self.class_counts[self.detector_cls_name] = self.class_counts.get(self.detector_cls_name, 0) + 1

    @property
    def dominant_detector_class(self) -> str:
        if not self.class_counts:
            return self.detector_cls_name
        return max(self.class_counts.items(), key=lambda item: (item[1], item[0]))[0]


class SimpleIoUTracker:
    def __init__(self, association_mode: str = "class-aware", iou_threshold: float = 0.3, max_missed: int = 5):
        if association_mode not in {"class-aware", "class-agnostic"}:
            raise ValueError(f"Unsupported association mode: {association_mode}")
        self.association_mode = association_mode
        self.iou_threshold = float(iou_threshold)
        self.max_missed = int(max_missed)
        self.tracks: Dict[int, Track] = {}
        self._next_track_id = 1

    def _eligible(self, track: Track, det: Detection) -> bool:
        if self.association_mode == "class-aware":
            return track.detector_cls_id == det.cls_id
        return True

    def _spawn_track(self, det: Detection, frame_index: int) -> Track:
        track = Track(
            track_id=self._next_track_id,
            bbox=[float(v) for v in det.bbox],
            detector_cls_id=int(det.cls_id),
            detector_cls_name=det.cls_name,
            last_conf=float(det.conf),
            start_frame=int(frame_index),
            last_frame=int(frame_index),
        )
        self.tracks[track.track_id] = track
        self._next_track_id += 1
        return track

    def update(self, detections: Sequence[Detection], frame_index: int) -> Dict[str, object]:
        active_tracks = list(self.tracks.values())
        candidate_pairs: List[Tuple[float, int, int]] = []
        for ti, track in enumerate(active_tracks):
            for di, det in enumerate(detections):
                if not self._eligible(track, det):
                    continue
                iou = xyxy_iou(track.bbox, det.bbox)
                if iou >= self.iou_threshold:
                    candidate_pairs.append((iou, ti, di))

        candidate_pairs.sort(key=lambda item: item[0], reverse=True)
        used_tracks = set()
        used_dets = set()
        matched: List[Dict[str, object]] = []

        for iou, ti, di in candidate_pairs:
            if ti in used_tracks or di in used_dets:
                continue
            track = active_tracks[ti]
            det = detections[di]
            track.update(det, frame_index)
            used_tracks.add(ti)
            used_dets.add(di)
            matched.append({"track": track, "detection": det, "iou": float(iou), "new_track": False})

        for di, det in enumerate(detections):
            if di in used_dets:
                continue
            track = self._spawn_track(det, frame_index)
            matched.append({"track": track, "detection": det, "iou": None, "new_track": True})

        finished_tracks: List[Track] = []
        for ti, track in enumerate(active_tracks):
            if ti in used_tracks:
                continue
            track.misses += 1
            if track.misses > self.max_missed:
                finished_tracks.append(track)

        for track in finished_tracks:
            self.tracks.pop(track.track_id, None)

        matched.sort(key=lambda item: item["track"].track_id)
        return {
            "matched": matched,
            "finished_tracks": finished_tracks,
            "active_tracks": list(self.tracks.values()),
        }
