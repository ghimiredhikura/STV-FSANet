import sys

import torch
from tqdm import tqdm

from tvafs_net.utils.metrics import classification_metrics


@torch.no_grad()
def evaluate(model, loader, device, criterion, use_amp=False):
    model.eval()
    total_loss, total_n = 0.0, 0
    y_true, y_pred = [], []
    amp_enabled = bool(use_amp and str(device).startswith("cuda"))
    use_tqdm = bool(getattr(sys.stdout, "isatty", lambda: False)())
    log_every = 100

    progress = tqdm(loader, desc="eval", leave=False, miniters=100) if use_tqdm else loader

    for batch_idx, batch in enumerate(progress, start=1):
        crops = batch["crops"].to(device)
        geom = batch["geom"].to(device)
        labels = batch["labels"].to(device)
        lengths = batch["lengths"].to(device)
        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            logits = model(crops, geom, lengths)
            loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        total_n += labels.size(0)
        preds = logits.argmax(dim=1)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

        if not use_tqdm and (batch_idx % log_every == 0 or batch_idx == len(loader)):
            print(
                f"eval batch {batch_idx}/{len(loader)} | "
                f"loss={total_loss / max(total_n, 1):.4f}",
                flush=True,
            )

    if not total_n:
        raise ValueError("Evaluation split has no eligible tracklets.")
    stats = classification_metrics(y_true, y_pred, num_classes=logits.shape[1])
    stats["loss"] = total_loss / max(total_n, 1)
    return stats
