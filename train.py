import argparse
import json
import random
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from tvafs_net.data.datasets import TemporalTrackDataset, collate_temporal_batch
from tvafs_net.data.transforms import build_crop_transform
from tvafs_net.engine.losses import build_loss
from tvafs_net.engine.trainer import train_one_epoch
from tvafs_net.engine.evaluator import evaluate
from tvafs_net.models.tvafs_net import DualBranchGRUVerifier
from tvafs_net.utils.misc import load_config, set_seed, ensure_dir, save_checkpoint

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def set_backbone_trainable(model, trainable):
    for param in model.crop_encoder.backbone.parameters():
        param.requires_grad = bool(trainable)


def count_trainable_parameters(model):
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def build_optimizer(model, cfg):
    return torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=cfg['train']['lr'],
        weight_decay=cfg['train']['weight_decay'],
    )


def build_dataloader(
    dataset,
    batch_size,
    shuffle,
    num_workers,
    collate_fn,
    cfg_section,
    sampler=None,
):
    num_workers = int(num_workers)
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": bool(shuffle and sampler is None),
        "num_workers": num_workers,
        "collate_fn": collate_fn,
        "pin_memory": bool(cfg_section.get("pin_memory", torch.cuda.is_available())),
    }
    if sampler is not None:
        loader_kwargs["sampler"] = sampler
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(cfg_section.get("persistent_workers", True))
        prefetch_factor = cfg_section.get("prefetch_factor")
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(**loader_kwargs)


def build_loaders(cfg):
    transform = build_crop_transform(cfg['train']['image_size'])
    print("Loading train dataset...")
    train_ds = TemporalTrackDataset(
        manifest_path=cfg['data']['train_manifest'],
        transform=transform,
        class_map=cfg['data']['class_map'],
        min_len=cfg['train']['min_track_len'],
        prefix_mode=cfg['train']['prefix_mode'],
        prefix_steps=tuple(cfg['train'].get('prefix_steps', [])),
        sampling_mode=cfg['train'].get('sampling_mode', 'all'),
        sample_stride=cfg['train'].get('sample_stride', 1),
        target_fps=cfg['train'].get('target_fps'),
        geom_k_window=cfg['train'].get('geom_k_window', 5),
        max_seq_len=cfg['train'].get('max_seq_len'),
        min_prefix_len=cfg['train'].get('min_prefix_len', 5),
        max_prefix_count=cfg['train'].get('max_prefix_count', 6),
        load_crops=cfg['model'].get('use_appearance', True),
    )
    print(f"Train samples: {len(train_ds)}")

    print("Loading val dataset...")
    val_ds = TemporalTrackDataset(
        manifest_path=cfg['data']['val_manifest'],
        transform=transform,
        class_map=cfg['data']['class_map'],
        min_len=cfg['train']['min_track_len'],
        prefix_mode=False,
        sampling_mode=cfg['val'].get('sampling_mode', cfg['train'].get('sampling_mode', 'all')),
        sample_stride=cfg['val'].get('sample_stride', cfg['train'].get('sample_stride', 1)),
        target_fps=cfg['val'].get('target_fps', cfg['train'].get('target_fps')),
        geom_k_window=cfg['train'].get('geom_k_window', 5),
        max_seq_len=cfg['val'].get('max_seq_len', cfg['train'].get('max_seq_len')),
        min_prefix_len=cfg['train'].get('min_prefix_len', 5),
        max_prefix_count=cfg['train'].get('max_prefix_count', 6),
        load_crops=cfg['model'].get('use_appearance', True),
    )
    print(f"Val samples: {len(val_ds)}")
    sampling_strategy = str(cfg["train"].get("sampling_strategy", "shuffle")).lower()
    train_sampler = None
    if sampling_strategy == "class_balanced":
        label_counts = train_ds.get_label_counts()
        sample_weights = [
            1.0 / float(label_counts[int(item["label"])])
            for item in train_ds.samples
        ]
        train_sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_ds),
            replacement=True,
        )
        print(
            "Training sampler: class-balanced inverse-frequency oversampling "
            f"with replacement ({len(train_ds)} samples/epoch)"
        )
    elif sampling_strategy != "shuffle":
        raise ValueError(f"Unsupported sampling_strategy: {sampling_strategy}")

    train_loader = build_dataloader(
        dataset=train_ds,
        batch_size=cfg['train']['batch_size'],
        shuffle=True,
        num_workers=cfg['train']['num_workers'],
        collate_fn=collate_temporal_batch,
        cfg_section=cfg['train'],
        sampler=train_sampler,
    )
    val_loader = build_dataloader(
        dataset=val_ds,
        batch_size=cfg['val']['batch_size'],
        shuffle=False,
        num_workers=cfg['val']['num_workers'],
        collate_fn=collate_temporal_batch,
        cfg_section=cfg['val'],
    )
    return train_loader, val_loader, train_ds


def save_training_history(output_dir, history):
    history_path = output_dir / "training_history.json"
    with TemporaryDirectory(dir=output_dir) as temp:
        staging = Path(temp) / history_path.name
        staging.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        staging.replace(history_path)


def save_training_curves(output_dir, history):
    if plt is None or not history:
        return

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] for row in history]
    val_acc = [row["val_acc"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(epochs, train_loss, label="Train Loss", color="#1f77b4", linewidth=2)
    axes[0].plot(epochs, val_loss, label="Val Loss", color="#d62728", linewidth=2)
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, label="Train Acc", color="#2ca02c", linewidth=2)
    axes[1].plot(epochs, val_acc, label="Val Acc", color="#9467bd", linewidth=2)
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def load_training_history(output_dir):
    history_path = output_dir / "training_history.json"
    if not history_path.exists():
        return []
    with open(history_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_command_string(args):
    command = f"python train.py --config {args.config}"
    if args.resume:
        command += f" --resume {args.resume}"
    return command


def build_checkpoint_state(epoch, model, optimizer, scaler, best_acc, cfg):
    return {
        "epoch": int(epoch),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "best_acc": float(best_acc),
        "cfg": cfg,
        "rng_state": {
            "python": random.getstate(),
            "numpy": {
                "bit_generator": np.random.get_state()[0],
                "keys": torch.from_numpy(np.random.get_state()[1].copy()),
                "position": int(np.random.get_state()[2]),
                "has_gauss": int(np.random.get_state()[3]),
                "cached_gaussian": float(np.random.get_state()[4]),
            },
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }


def restore_rng_state(checkpoint):
    state = checkpoint.get("rng_state")
    if not state:
        print("Resume warning: checkpoint has no RNG state; continuation will not be bitwise reproducible.")
        return
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state(
        (
            numpy_state["bit_generator"],
            numpy_state["keys"].cpu().numpy().astype(np.uint32, copy=False),
            numpy_state["position"],
            numpy_state["has_gauss"],
            numpy_state["cached_gaussian"],
        )
    )
    torch_cpu_state = state["torch_cpu"]
    if not isinstance(torch_cpu_state, torch.Tensor):
        torch_cpu_state = torch.as_tensor(torch_cpu_state, dtype=torch.uint8)
    torch.set_rng_state(torch_cpu_state.detach().to(device="cpu", dtype=torch.uint8))
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch_cuda_states = [
            cuda_state.detach().to(device="cpu", dtype=torch.uint8)
            if isinstance(cuda_state, torch.Tensor)
            else torch.as_tensor(cuda_state, dtype=torch.uint8)
            for cuda_state in state["torch_cuda"]
        ]
        torch.cuda.set_rng_state_all(torch_cuda_states)


def save_run_config(output_dir, cfg, args):
    config_snapshot = dict(cfg)
    config_snapshot.setdefault("run_info", {})
    config_snapshot["run_info"]["config_path"] = str(Path(args.config).resolve())
    config_snapshot["run_info"]["saved_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    config_snapshot["run_info"]["command"] = build_command_string(args)
    if args.resume:
        config_snapshot["run_info"]["resume_path"] = str(Path(args.resume).resolve())

    out_path = output_dir / "config_used.yaml"
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config_snapshot, f, sort_keys=False, allow_unicode=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/ctx32.yaml')
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg['seed'])
    output_dir = Path(cfg['output_dir'])
    if args.resume is None and (output_dir / "last.pt").exists():
        parser.error(f"{output_dir} already contains a run. Set a new output_dir or pass --resume.")
    ensure_dir(output_dir)
    save_run_config(output_dir, cfg, args)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_loader, val_loader, train_ds = build_loaders(cfg)

    model_options = dict(cfg['model'])
    if args.resume:
        model_options["pretrained_backbone"] = False
    model = DualBranchGRUVerifier(**model_options).to(device)
    freeze_backbone_initial = bool(cfg['train'].get('freeze_backbone_initial', False))
    unfreeze_backbone_epoch = cfg['train'].get('unfreeze_backbone_epoch')
    use_amp = bool(cfg['train'].get('use_amp', True))
    resume_path = Path(args.resume).resolve() if args.resume else None
    history = load_training_history(output_dir)
    best_acc = -1.0
    start_epoch = 1
    resume_checkpoint = None

    if resume_path:
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resume_checkpoint = torch.load(resume_path, map_location=device, weights_only=True)
        model.load_state_dict(resume_checkpoint['model'])
        last_completed_epoch = int(resume_checkpoint.get('epoch', 0))
        start_epoch = last_completed_epoch + 1
        best_acc = float(resume_checkpoint.get('best_acc', best_acc))
        if history:
            last_history_epoch = int(history[-1].get("epoch", 0))
            if last_history_epoch != last_completed_epoch:
                print(
                    f"Resume warning: checkpoint epoch={last_completed_epoch} "
                    f"but training_history last epoch={last_history_epoch}. Continuing from checkpoint."
                )
                history = [row for row in history if int(row.get("epoch", 0)) <= last_completed_epoch]
        print(f"Resume checkpoint loaded from {resume_path} (last completed epoch: {last_completed_epoch})")

    epoch_durations = [float(row["epoch_time_sec"]) for row in history if row.get("epoch_time_sec") is not None]
    resume_elapsed_minutes = float(history[-1].get("elapsed_minutes", 0.0)) if history else 0.0

    backbone_trainable = True
    if freeze_backbone_initial:
        if unfreeze_backbone_epoch:
            # The resume checkpoint contains the optimizer used in the last
            # completed epoch. At the unfreeze boundary, load that frozen
            # optimizer first; the epoch-boundary branch below then unfreezes.
            backbone_trainable = start_epoch > int(unfreeze_backbone_epoch)
        else:
            backbone_trainable = False
    set_backbone_trainable(model, backbone_trainable)
    print(f"Backbone: {'trainable' if backbone_trainable else 'frozen'} at epoch {start_epoch} start")

    optimizer = build_optimizer(model, cfg)
    scaler = torch.amp.GradScaler('cuda', enabled=bool(use_amp and device == 'cuda'))
    if resume_checkpoint is not None:
        optimizer.load_state_dict(resume_checkpoint['optimizer'])
        scaler_state = resume_checkpoint.get('scaler')
        if scaler_state:
            scaler.load_state_dict(scaler_state)
        restore_rng_state(resume_checkpoint)
    criterion = build_loss(
        use_class_weights=cfg['train'].get('use_class_weights', True),
        label_counts=train_ds.get_label_counts(),
        num_classes=cfg['model']['num_classes'],
        class_weight_power=cfg['train'].get('class_weight_power', 1.0),
        normalize_class_weights=cfg['train'].get('normalize_class_weights', True),
        min_class_weight=cfg['train'].get('min_class_weight', 0.0),
        loss_type=cfg['train'].get('loss_type', 'cross_entropy'),
        focal_gamma=cfg['train'].get('focal_gamma', 2.0),
        device=device,
    )
    if cfg['train'].get('use_class_weights', True):
        print(f"Class weights: {criterion.weight.detach().cpu().tolist() if criterion.weight is not None else None}")
    else:
        print("Class weights: disabled")
    print(
        f"Loss: {cfg['train'].get('loss_type', 'cross_entropy')}"
        + (
            f" (gamma={float(cfg['train'].get('focal_gamma', 2.0)):g})"
            if str(cfg['train'].get('loss_type', 'cross_entropy')).lower() == 'focal'
            else ""
        )
    )
    print(f"Mixed precision: {'enabled' if use_amp and device == 'cuda' else 'disabled'}")
    print(f"Trainable parameters: {count_trainable_parameters(model):,}")
    if freeze_backbone_initial and unfreeze_backbone_epoch:
        print(f"Backbone unfreeze epoch: {int(unfreeze_backbone_epoch)}")

    if start_epoch > cfg['train']['epochs']:
        print(
            f"Checkpoint already completed epoch {start_epoch - 1}, "
            f"which meets/exceeds configured epochs={cfg['train']['epochs']}. Nothing to do."
        )
        return

    print(
        "Starting training..."
        if resume_checkpoint is None
        else f"Resuming training from epoch {start_epoch}/{cfg['train']['epochs']}"
    )

    run_start_time = time.time() - (resume_elapsed_minutes * 60.0)
    for epoch in range(start_epoch, cfg['train']['epochs'] + 1):
        if freeze_backbone_initial and unfreeze_backbone_epoch and epoch == int(unfreeze_backbone_epoch):
            set_backbone_trainable(model, True)
            optimizer = build_optimizer(model, cfg)
            scaler = torch.amp.GradScaler('cuda', enabled=bool(use_amp and device == 'cuda'))
            print(f"Backbone unfrozen at epoch {epoch}. Trainable parameters: {count_trainable_parameters(model):,}")
        epoch_start_time = time.time()
        train_stats = train_one_epoch(model, train_loader, optimizer, device, criterion, use_amp=use_amp, scaler=scaler)
        val_stats = evaluate(model, val_loader, device, criterion, use_amp=use_amp)
        epoch_duration = time.time() - epoch_start_time
        epoch_durations.append(epoch_duration)
        avg_epoch_time = sum(epoch_durations) / len(epoch_durations)
        remaining_epochs = cfg['train']['epochs'] - epoch
        eta_seconds = avg_epoch_time * remaining_epochs
        total_elapsed = time.time() - run_start_time
        eta_minutes = eta_seconds / 60.0
        elapsed_minutes = total_elapsed / 60.0

        print(
            f"[{epoch:03d}/{cfg['train']['epochs']:03d}] "
            f"train_loss={train_stats['loss']:.4f} train_acc={train_stats['acc']:.4f} | "
            f"val_loss={val_stats['loss']:.4f} val_acc={val_stats['acc']:.4f} "
            f"val_macro_f1={val_stats['macro_f1']:.4f} | "
            f"epoch_time={epoch_duration:.1f}s elapsed={elapsed_minutes:.1f}m eta={eta_minutes:.1f}m | "
            f"batch_avg[data={train_stats['timings']['data_wait']:.3f}s "
            f"to_device={train_stats['timings']['to_device']:.3f}s "
            f"forward={train_stats['timings']['forward_loss']:.3f}s "
            f"backward={train_stats['timings']['backward_step']:.3f}s]"
        )
        history.append({
            "epoch": epoch,
            "train_loss": float(train_stats["loss"]),
            "train_acc": float(train_stats["acc"]),
            "val_loss": float(val_stats["loss"]),
            "val_acc": float(val_stats["acc"]),
            "val_macro_f1": float(val_stats["macro_f1"]),
            "epoch_time_sec": float(epoch_duration),
            "elapsed_minutes": float(elapsed_minutes),
            "eta_minutes": float(eta_minutes),
            "avg_batch_data_wait_sec": float(train_stats["timings"]["data_wait"]),
            "avg_batch_to_device_sec": float(train_stats["timings"]["to_device"]),
            "avg_batch_forward_sec": float(train_stats["timings"]["forward_loss"]),
            "avg_batch_backward_sec": float(train_stats["timings"]["backward_step"]),
        })
        save_training_history(output_dir, history)
        save_training_curves(output_dir, history)
        if val_stats['acc'] > best_acc:
            best_acc = val_stats['acc']
            save_checkpoint(
                build_checkpoint_state(
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    best_acc=best_acc,
                    cfg=cfg,
                ),
                output_dir / 'best.pt',
            )
            print('Saved best checkpoint.')
        save_checkpoint(
            build_checkpoint_state(
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                best_acc=best_acc,
                cfg=cfg,
            ),
            output_dir / 'last.pt',
        )


if __name__ == '__main__':
    main()
