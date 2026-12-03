import torch
import torch.nn as nn
import timm


class RepViTEncoder(nn.Module):
    def __init__(self, model_name='repvit_m0', pretrained=True, out_dim=256):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool='')
        self.pool = nn.AdaptiveAvgPool2d(1)
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 128, 128)
            y = self.backbone.forward_features(dummy)
            in_dim = y.shape[1] if y.ndim == 4 else y.shape[1]
        self.proj = nn.Linear(in_dim, out_dim)
        self.out_dim = out_dim

    def forward(self, x):
        y = self.backbone.forward_features(x)
        if y.ndim == 4:
            y = self.pool(y).flatten(1)
        return self.proj(y)
