import torch
import torch.nn as nn


class GeomProjector(nn.Module):
    def __init__(self, in_dim=18, out_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, out_dim),
        )

    def forward(self, x):
        return self.net(x)

class RecentBufferPool(nn.Module):
    def __init__(self, k_recent=12):
        super().__init__()
        self.k_recent = k_recent

    def forward(self, seq_out, lengths):
        pooled = []
        for i in range(seq_out.shape[0]):
            L = int(lengths[i].item())
            s = max(0, L - self.k_recent)
            pooled.append(seq_out[i, s:L].mean(dim=0))
        return torch.stack(pooled, dim=0)
