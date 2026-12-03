import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tvafs_net.data.datasets import TemporalTrackDataset, collate_temporal_batch
from tvafs_net.data.transforms import build_crop_transform
from tvafs_net.engine.losses import build_loss
from tvafs_net.engine.evaluator import evaluate
from tvafs_net.models.tvafs_net import DualBranchGRUVerifier
from tvafs_net.utils.misc import load_config


ID_TO_CLASS = {
    0: "fire",
    1: "smoke",
    2: "false_firesmoke",
}


def build_dataloader(dataset, batch_size, shuffle, num_workers, collate_fn, cfg_section):
    num_workers = int(num_workers)
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "collate_fn": collate_fn,
        "pin_memory": bool(cfg_section.get("pin_memory", False)),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(cfg_section.get("persistent_workers", True))
        prefetch_factor = cfg_section.get("prefetch_factor")
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(**loader_kwargs)


def get_class_names(num_classes):
    return [ID_TO_CLASS.get(i, f"class_{i}") for i in range(num_classes)]


def format_confusion_matrix(confusion_matrix, class_names):
    if not confusion_matrix:
        return "N/A"

    col_width = max(
        7,
        max(len(name) for name in class_names),
        max(len(str(v)) for row in confusion_matrix for v in row),
    ) + 2

    header = " " * (col_width + 1) + "".join(f"{name:>{col_width}}" for name in class_names)
    sep = "-" * len(header)
    rows = [header, sep]
    for i, row in enumerate(confusion_matrix):
        row_name = class_names[i] if i < len(class_names) else f"class_{i}"
        row_cells = "".join(f"{int(v):>{col_width}}" for v in row)
        rows.append(f"{row_name:>{col_width}} {row_cells}")
    return "\n".join(rows)


def compute_classwise_accuracy(confusion_matrix, class_names):
    if not confusion_matrix:
        return []
    acc_rows = []
    for i, row in enumerate(confusion_matrix):
        row_sum = float(sum(row))
        correct = float(row[i]) if i < len(row) else 0.0
        acc = (correct / row_sum) if row_sum > 0 else 0.0
        name = class_names[i] if i < len(class_names) else f"class_{i}"
        acc_rows.append((name, acc, int(correct), int(row_sum)))
    return acc_rows


def build_eval_report_text(stats, split, manifest_path, checkpoint_path, num_classes):
    class_names = get_class_names(num_classes)
    classwise_acc = compute_classwise_accuracy(stats.get("confusion_matrix", []), class_names)
    lines = []
    lines.append("")
    lines.append("=" * 72)
    lines.append("STV-FSANet Evaluation Report")
    lines.append("=" * 72)
    lines.append(f"Split      : {split}")
    lines.append(f"Manifest   : {manifest_path}")
    lines.append(f"Checkpoint : {checkpoint_path}")
    lines.append("-" * 72)
    lines.append(f"Accuracy   : {stats.get('acc', 0.0):.4f}")
    lines.append(f"Macro F1   : {stats.get('macro_f1', 0.0):.4f}")
    lines.append(f"Loss       : {stats.get('loss', 0.0):.6f}")
    if classwise_acc:
        lines.append("Class Acc  :")
        for name, acc, correct, total in classwise_acc:
            lines.append(f"  - {name:<16} {acc:.4f}  ({correct}/{total})")
    lines.append("-" * 72)
    lines.append("Confusion Matrix (rows = GT, cols = Pred)")
    lines.append(format_confusion_matrix(stats.get("confusion_matrix", []), class_names))
    lines.append("=" * 72)
    return "\n".join(lines)


def print_eval_report(stats, split, manifest_path, checkpoint_path, num_classes):
    print(build_eval_report_text(stats, split, manifest_path, checkpoint_path, num_classes))


def save_eval_outputs(stats, split, manifest_path, checkpoint_path, num_classes, output_dir=None):
    checkpoint = Path(checkpoint_path)
    output_dir = Path(output_dir) if output_dir is not None else checkpoint.parent / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    report_text = build_eval_report_text(
        stats=stats,
        split=split,
        manifest_path=manifest_path,
        checkpoint_path=checkpoint_path,
        num_classes=num_classes,
    )
    txt_path = output_dir / f"eval_{split}.txt"
    txt_path.write_text(report_text + "\n", encoding="utf-8")

    payload = {
        "split": split,
        "manifest": str(manifest_path),
        "checkpoint": str(checkpoint_path),
        "stats": stats,
    }
    json_path = output_dir / f"eval_{split}.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return txt_path, json_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/ctx32.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--json-only", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional directory for evaluation reports. Defaults to <checkpoint_dir>/eval.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    transform = build_crop_transform(cfg["train"]["image_size"])
    manifest_key = f"{args.split}_manifest"
    if manifest_key not in cfg["data"]:
        raise KeyError(f"Missing '{manifest_key}' in config data section.")

    eval_ds = TemporalTrackDataset(
        manifest_path=cfg["data"][manifest_key],
        transform=transform,
        class_map=cfg["data"]["class_map"],
        min_len=cfg["train"]["min_track_len"],
        prefix_mode=False,
        sampling_mode=cfg["val"].get("sampling_mode", cfg["train"].get("sampling_mode", "all")),
        sample_stride=cfg["val"].get("sample_stride", cfg["train"].get("sample_stride", 1)),
        target_fps=cfg["val"].get("target_fps", cfg["train"].get("target_fps")),
        geom_k_window=cfg["train"].get("geom_k_window", 5),
        max_seq_len=cfg["val"].get("max_seq_len", cfg["train"].get("max_seq_len")),
        min_prefix_len=cfg["train"].get("min_prefix_len", 5),
        max_prefix_count=cfg["train"].get("max_prefix_count", 6),
        load_crops=cfg["model"].get("use_appearance", True),
    )
    eval_loader = build_dataloader(
        dataset=eval_ds,
        batch_size=cfg["val"]["batch_size"],
        shuffle=False,
        num_workers=cfg["val"]["num_workers"],
        collate_fn=collate_temporal_batch,
        cfg_section=cfg["val"],
    )
    criterion = build_loss(
        num_classes=cfg["model"]["num_classes"],
        device=device,
    )
    use_amp = bool(cfg["train"].get("use_amp", True))

    model_options = {**cfg["model"], "pretrained_backbone": False}
    model = DualBranchGRUVerifier(**model_options).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])

    print(f"Evaluating split: {args.split}")
    print(f"Manifest: {cfg['data'][manifest_key]}")
    stats = evaluate(model, eval_loader, device, criterion, use_amp=use_amp)
    txt_path, json_path = save_eval_outputs(
        stats=stats,
        split=args.split,
        manifest_path=cfg["data"][manifest_key],
        checkpoint_path=args.checkpoint,
        num_classes=cfg["model"]["num_classes"],
        output_dir=args.output_dir,
    )
    if args.json_only:
        print(json.dumps(stats, indent=2))
    else:
        print_eval_report(
            stats=stats,
            split=args.split,
            manifest_path=cfg["data"][manifest_key],
            checkpoint_path=args.checkpoint,
            num_classes=cfg["model"]["num_classes"],
        )
    print("")
    print(f"Saved report: {txt_path}")
    print(f"Saved stats : {json_path}")

if __name__ == "__main__":
    main()
