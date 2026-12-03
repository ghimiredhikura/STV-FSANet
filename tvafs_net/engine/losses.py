import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_class_weights(label_counts, num_classes, power=1.0, normalize=True, min_weight=0.0):
    counts = []
    for class_id in range(num_classes):
        counts.append(float(label_counts.get(class_id, 0)))

    non_zero = [c for c in counts if c > 0]
    if not non_zero:
        return None

    total = sum(non_zero)
    weights = []
    for count in counts:
        if count <= 0:
            weight = 0.0
        else:
            weight = (total / count) ** float(power)
        weight = max(float(min_weight), weight)
        weights.append(weight)

    if normalize:
        mean_w = sum(weights) / max(len(weights), 1)
        if mean_w > 0:
            weights = [w / mean_w for w in weights]

    return torch.tensor(weights, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Multiclass focal loss using the model probability of the target class."""

    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = float(gamma)
        if weight is None:
            self.register_buffer("weight", None)
        else:
            self.register_buffer("weight", weight)

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=1)
        target_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        target_probs = target_log_probs.exp()
        losses = -((1.0 - target_probs) ** self.gamma) * target_log_probs
        if self.weight is not None:
            losses = losses * self.weight.gather(0, targets)
        return losses.mean()


def build_loss(
    use_class_weights=False,
    label_counts=None,
    num_classes=3,
    class_weight_power=1.0,
    normalize_class_weights=True,
    min_class_weight=0.0,
    loss_type="cross_entropy",
    focal_gamma=2.0,
    device=None,
):
    weight = None
    if use_class_weights and label_counts:
        weight = compute_class_weights(
            label_counts=label_counts,
            num_classes=num_classes,
            power=class_weight_power,
            normalize=normalize_class_weights,
            min_weight=min_class_weight,
        )
        if weight is not None and device is not None:
            weight = weight.to(device)

    loss_type = str(loss_type).lower()
    if loss_type in {"cross_entropy", "ce"}:
        return nn.CrossEntropyLoss(weight=weight)
    if loss_type == "focal":
        return FocalLoss(gamma=focal_gamma, weight=weight)
    raise ValueError(f"Unsupported loss_type: {loss_type}")
