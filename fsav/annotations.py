import argparse
from collections import defaultdict
from hashlib import file_digest
import gzip
import json
import math
from pathlib import Path, PurePosixPath
import re


SOURCES = ("firesense", "furg", "kmu", "bilkent-visifire", "smokenet-projectx")
LABELS = ("fire", "smoke", "false_firesmoke")
LABEL_IDS = {label: index for index, label in enumerate(LABELS)}


def read_annotations(path, source):
    """Load and validate metadata for one source."""
    seen = set()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
                validate_record(record, source, seen)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            yield record


def validate_record(record, source, seen):
    if record["schema_version"] != 1 or record["source"] != source:
        raise ValueError("unsupported schema version or incorrect source")
    relative = PurePosixPath(record["video"])
    if (
        not relative.name
        or relative.is_absolute()
        or ".." in relative.parts
        or any(ch in record["video"] for ch in ("\\", ":", "\0"))
        or relative.as_posix() in seen
    ):
        raise ValueError("invalid or repeated relative video path")
    seen.add(relative.as_posix())
    if not re.fullmatch(r"[0-9a-f]{64}", record["sha256"]):
        raise ValueError("invalid video SHA-256")
    if type(record["size_bytes"]) is not int or record["size_bytes"] < 1:
        raise ValueError("invalid video size")
    info = record["video_info"]
    for field in ("width", "height", "frame_count"):
        if type(info[field]) is not int or info[field] < 1:
            raise ValueError(f"invalid {field}")
    if not math.isfinite(info["fps"]) or info["fps"] <= 0:
        raise ValueError("invalid frame rate")

    track_ids = set()
    if not record["tracks"]:
        raise ValueError("video record contains no tracks")
    for track in record["tracks"]:
        track_id = track["track_id"]
        observations = track["observations"]
        if type(track_id) is not int or track_id < 0 or track_id in track_ids:
            raise ValueError(f"invalid or repeated track ID {track_id}")
        if track["label"] not in LABEL_IDS or len(observations) < 5:
            raise ValueError(f"invalid label or too few observations in track {track_id}")
        track_ids.add(track_id)
        last = -1
        for index, x1, y1, x2, y2 in observations:
            if type(index) is not int or not last < index < info["frame_count"]:
                raise ValueError(f"invalid frame order or bounds in track {track_id}")
            if (
                not all(math.isfinite(v) for v in (x1, y1, x2, y2))
                or not x1 < x2
                or not y1 < y2
                or min(x2, y2) <= 0
                or x1 >= info["width"]
                or y1 >= info["height"]
            ):
                raise ValueError(f"invalid bounding box in track {track_id}, frame {index}")
            last = index


class VideoFiles:
    """Match extracted upstream files, checking exact content before decoding."""

    def __init__(self, root):
        self.root = root.resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Source directory does not exist: {self.root}")
        self.by_name = defaultdict(list)
        for path in sorted(self.root.rglob("*")):
            if path.is_file():
                self.by_name[path.name.casefold()].append(path)
        self.digests = {}

    def find(self, record):
        relative = PurePosixPath(record["video"])
        canonical = self.root.joinpath(*relative.parts)
        candidates = list(dict.fromkeys([canonical, *self.by_name[relative.name.casefold()]]))
        for candidate in candidates:
            if not candidate.is_file() or candidate.stat().st_size != record["size_bytes"]:
                continue
            if candidate not in self.digests:
                with candidate.open("rb") as stream:
                    self.digests[candidate] = file_digest(stream, "sha256").hexdigest()
            if self.digests[candidate] == record["sha256"]:
                return candidate
        if any(candidate.is_file() for candidate in candidates):
            raise ValueError("matching filename found, but size or SHA-256 differs")
        raise FileNotFoundError("video file missing")


def main():
    parser = argparse.ArgumentParser(description="List video filenames used by the public FSAV annotations.")
    parser.add_argument("--source", choices=SOURCES, required=True)
    parser.add_argument("--annotations", type=Path, default=Path("annotations"))
    args = parser.parse_args()
    for record in read_annotations(args.annotations / f"{args.source}.jsonl.gz", args.source):
        print(record["video"])


if __name__ == "__main__":
    main()
