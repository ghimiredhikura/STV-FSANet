# SPDX-License-Identifier: AGPL-3.0-only
"""Export a trusted Ultralytics training checkpoint for detector inference."""

import argparse
from pathlib import Path

import torch
from ultralytics.nn.tasks import torch_safe_load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.checkpoint.is_file() or args.output.exists():
        parser.error("Provide an existing checkpoint and a new output path.")

    checkpoint, _ = torch_safe_load(str(args.checkpoint))
    detector = checkpoint.get("ema") or checkpoint["model"]
    if detector.names != {0: "fire", 1: "smoke"}:
        parser.error("Expected a two-class fire/smoke detector.")
    detector.eval().requires_grad_(False)
    detector.args = {"task": "detect", "imgsz": 640}
    detector.yaml.pop("yaml_file", None)
    if hasattr(detector, "criterion"):
        del detector.criterion

    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {name: checkpoint[name] for name in ("version", "license", "docs")}
    torch.save({"model": detector, **metadata}, args.output)


if __name__ == "__main__":
    main()
