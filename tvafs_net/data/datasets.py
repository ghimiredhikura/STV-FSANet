import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from tvafs_net.data.geometry import bbox_to_geom_features
from tvafs_net.data.sampling import select_sample_indexes


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_cache(cache_path):
    return torch.load(cache_path, map_location="cpu", weights_only=True)


def resolve_manifest_path(manifest_path, value):
    path = Path(value)
    relative = manifest_path.parent / path
    if path.is_absolute():
        return path
    return relative if relative.exists() or not path.exists() else path


def apply_max_seq_len(frames, max_seq_len):
    if max_seq_len is None:
        return frames
    max_seq_len = int(max_seq_len)
    if max_seq_len <= 0 or len(frames) <= max_seq_len:
        return frames
    return frames[-max_seq_len:]


def dynamic_prefix_lengths(num_frames, min_prefix_len, max_prefix_count):
    if num_frames <= 0:
        return []

    min_prefix_len = max(1, int(min_prefix_len))
    max_prefix_count = max(1, int(max_prefix_count))

    if num_frames <= min_prefix_len:
        return [num_frames]

    ratios = [0.15, 0.25, 0.40, 0.60, 0.80, 1.0]
    lengths = {min(min_prefix_len, num_frames), num_frames}
    for ratio in ratios:
        lengths.add(max(min_prefix_len, int(round(num_frames * ratio))))

    lengths = sorted(length for length in lengths if min_prefix_len <= length <= num_frames)
    if len(lengths) <= max_prefix_count:
        return lengths

    selected = []
    for i in range(max_prefix_count):
        pos = round(i * (len(lengths) - 1) / max(1, max_prefix_count - 1))
        selected.append(lengths[int(pos)])
    return sorted(set(selected))


class TemporalTrackDataset(Dataset):
    def __init__(
        self,
        manifest_path,
        transform,
        class_map,
        min_len=3,
        prefix_mode=True,
        prefix_steps=None,
        sampling_mode="all",
        sample_stride=1,
        target_fps=None,
        geom_k_window=5,
        max_seq_len=None,
        min_prefix_len=5,
        max_prefix_count=6,
        load_crops=True,
    ):
        self.manifest_path = Path(manifest_path)
        self.transform = transform
        self.class_map = (
            {int(k): int(v) for k, v in class_map.items()}
            if isinstance(class_map, dict)
            else class_map
        )
        self.min_len = int(min_len)
        self.prefix_mode = bool(prefix_mode)
        self.prefix_steps = tuple(int(x) for x in prefix_steps) if prefix_steps else ()
        self.sampling_mode = sampling_mode
        self.sample_stride = int(sample_stride)
        self.target_fps = target_fps
        self.geom_k_window = int(geom_k_window)
        self.max_seq_len = int(max_seq_len) if max_seq_len is not None else None
        self.min_prefix_len = int(min_prefix_len)
        self.max_prefix_count = int(max_prefix_count)
        self.load_crops = bool(load_crops)
        self.samples = []
        self._build_index()

    def _build_index(self):
        manifest_rows = load_jsonl(self.manifest_path)
        for manifest_row in manifest_rows:
            cache_path = manifest_row.get("cache_path")
            if cache_path:
                meta = manifest_row
                meta_path = resolve_manifest_path(self.manifest_path, cache_path)
            else:
                meta_path = resolve_manifest_path(self.manifest_path, manifest_row["meta_path"])
                meta = load_json(meta_path)

            label_id = self.class_map[int(meta["label_id"])]
            frame_indices = [int(v) for v in meta["frame_indices"]]
            frame_files = meta.get("frame_files") if cache_path else meta["frame_files"]
            if frame_files is None:
                frame_files = [None] * len(frame_indices)
            orig_bboxes_xyxy = meta["orig_bboxes_xyxy"]
            confidences = meta.get("confidences", [None] * len(frame_files))
            video_info = meta.get("video_info", {})
            fps = float(video_info.get("fps", 0) or 0)

            if not (len(frame_files) == len(frame_indices) == len(orig_bboxes_xyxy)):
                continue

            selected_indexes = select_sample_indexes(
                num_frames=len(frame_files),
                frame_indices=frame_indices,
                fps=fps,
                sampling_mode=self.sampling_mode,
                sample_stride=self.sample_stride,
                target_fps=self.target_fps,
            )

            frames = []
            for idx in selected_indexes:
                frames.append(
                    {
                        "image_path": str(meta_path.parent / frame_files[idx]) if not cache_path else None,
                        "frame_index": frame_indices[idx],
                        "bbox": orig_bboxes_xyxy[idx],
                        "confidence": confidences[idx],
                        "cache_frame_index": idx if cache_path else None,
                    }
                )

            frames = apply_max_seq_len(frames, self.max_seq_len)
            if len(frames) < self.min_len:
                continue

            base_item = {
                "sample_id": meta["sample_id"],
                "track_id": int(meta["track_id"]),
                "label": label_id,
                "label_name": meta.get("label_name"),
                "dataset_name": meta.get("dataset_name"),
                "video_info": video_info,
                "meta_path": str(meta_path),
                "cache_path": str(meta_path) if cache_path else None,
                "frames": frames,
            }

            if self.prefix_mode:
                if self.prefix_steps:
                    lengths = [p for p in self.prefix_steps if self.min_len <= p <= len(frames)]
                    if len(frames) not in lengths:
                        lengths.append(len(frames))
                else:
                    lengths = dynamic_prefix_lengths(
                        num_frames=len(frames),
                        min_prefix_len=max(self.min_len, self.min_prefix_len),
                        max_prefix_count=self.max_prefix_count,
                    )
                for seq_len in lengths:
                    item = dict(base_item)
                    item["frames"] = frames[:seq_len]
                    item["sequence_length"] = seq_len
                    self.samples.append(item)
            else:
                base_item["sequence_length"] = len(frames)
                self.samples.append(base_item)

    def __len__(self):
        return len(self.samples)

    def get_label_counts(self):
        counts = Counter()
        for item in self.samples:
            counts[int(item["label"])] += 1
        return dict(sorted(counts.items()))

    def _load_crop(self, image_path):
        with Image.open(image_path) as image:
            return self.transform(image.convert("RGB"))

    def _load_cached_crops(self, cache_path, frames):
        cache = load_cache(cache_path)
        images = cache["images_uint8"]
        selected = []
        for frame in frames:
            idx = int(frame["cache_frame_index"])
            img = images[idx].to(dtype=torch.float32) / 255.0
            selected.append(img)
        return torch.stack(selected, dim=0)

    def __getitem__(self, idx):
        item = self.samples[idx]
        frames = item["frames"]
        bboxes = [frame["bbox"] for frame in frames]
        frame_indices = [int(frame["frame_index"]) for frame in frames]
        video_info = item.get("video_info", {})
        image_width = int(video_info.get("width", 0) or 0)
        image_height = int(video_info.get("height", 0) or 0)
        fps = float(video_info.get("fps", 0) or 0)

        geom = bbox_to_geom_features(
            boxes=bboxes,
            image_width=image_width,
            image_height=image_height,
            k_window=self.geom_k_window,
            frame_indices=frame_indices,
            fps=fps,
        )
        if not self.load_crops:
            # Preserve the temporal dimension expected by the common collate/model
            # interface without decoding or transferring unused ROI image data.
            crops = torch.zeros((len(frames), 3, 1, 1), dtype=torch.float32)
        elif item.get("cache_path"):
            crops = self._load_cached_crops(item["cache_path"], frames)
        else:
            crops = torch.stack([self._load_crop(frame["image_path"]) for frame in frames], dim=0)

        return {
            "sample_id": item["sample_id"],
            "track_id": item["track_id"],
            "dataset_name": item.get("dataset_name"),
            "meta_path": item.get("meta_path"),
            "crops": crops,
            "geom": torch.tensor(geom, dtype=torch.float32),
            "label": torch.tensor(item["label"], dtype=torch.long),
            "length": len(frames),
            "frame_indices": torch.tensor(frame_indices, dtype=torch.long),
        }


def collate_temporal_batch(batch):
    batch_size = len(batch)
    lengths = torch.tensor([item["length"] for item in batch], dtype=torch.long)
    max_len = int(lengths.max())
    crop_shape = batch[0]["crops"].shape[1:]
    geom_dim = batch[0]["geom"].shape[1]

    padded_crops = torch.zeros(batch_size, max_len, *crop_shape, dtype=batch[0]["crops"].dtype)
    padded_geom = torch.zeros(batch_size, max_len, geom_dim, dtype=torch.float32)
    padded_frame_indices = torch.zeros(batch_size, max_len, dtype=torch.long)
    labels = torch.stack([item["label"] for item in batch], dim=0)
    mask = torch.zeros(batch_size, max_len, dtype=torch.bool)

    sample_ids = []
    track_ids = []
    dataset_names = []
    meta_paths = []

    for i, item in enumerate(batch):
        seq_len = item["length"]
        padded_crops[i, :seq_len] = item["crops"]
        padded_geom[i, :seq_len] = item["geom"]
        padded_frame_indices[i, :seq_len] = item["frame_indices"]
        mask[i, :seq_len] = True
        sample_ids.append(item["sample_id"])
        track_ids.append(item["track_id"])
        dataset_names.append(item["dataset_name"])
        meta_paths.append(item["meta_path"])

    return {
        "sample_ids": sample_ids,
        "track_ids": track_ids,
        "dataset_names": dataset_names,
        "meta_paths": meta_paths,
        "crops": padded_crops,
        "geom": padded_geom,
        "labels": labels,
        "lengths": lengths,
        "mask": mask,
        "frame_indices": padded_frame_indices,
    }
