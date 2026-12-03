import sys
import time

import torch
from tqdm import tqdm


def train_one_epoch(model, loader, optimizer, device, criterion, use_amp=False, scaler=None):
    model.train()
    total_loss, total_correct, total_n = 0.0, 0, 0
    amp_enabled = bool(use_amp and str(device).startswith("cuda"))
    use_tqdm = bool(getattr(sys.stdout, "isatty", lambda: False)())
    log_every = 100
    timings = {
        "data_wait": 0.0,
        "to_device": 0.0,
        "forward_loss": 0.0,
        "backward_step": 0.0,
    }

    iterator = iter(loader)
    progress = tqdm(range(len(loader)), desc="train", leave=False, miniters=100) if use_tqdm else range(len(loader))

    for batch_idx in progress:
        t0 = time.perf_counter()
        batch = next(iterator)
        timings["data_wait"] += time.perf_counter() - t0

        t1 = time.perf_counter()
        crops = batch["crops"].to(device)
        geom = batch["geom"].to(device)
        labels = batch["labels"].to(device)
        lengths = batch["lengths"].to(device)
        timings["to_device"] += time.perf_counter() - t1

        optimizer.zero_grad()
        t2 = time.perf_counter()
        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            logits = model(crops, geom, lengths)
            loss = criterion(logits, labels)
        timings["forward_loss"] += time.perf_counter() - t2

        t3 = time.perf_counter()
        if amp_enabled and scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        timings["backward_step"] += time.perf_counter() - t3

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_n += labels.size(0)

        one_based_idx = batch_idx + 1
        if not use_tqdm and (one_based_idx % log_every == 0 or one_based_idx == len(loader)):
            print(
                f"train batch {one_based_idx}/{len(loader)} | "
                f"loss={total_loss / max(total_n, 1):.4f} "
                f"acc={total_correct / max(total_n, 1):.4f}",
                flush=True,
            )

    num_batches = max(len(loader), 1)
    return {
        "loss": total_loss / max(total_n, 1),
        "acc": total_correct / max(total_n, 1),
        "timings": {k: v / num_batches for k, v in timings.items()},
    }
