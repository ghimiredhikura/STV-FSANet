import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from tvafs_net.models.repvit_encoder import RepViTEncoder
from tvafs_net.models.modules import GeomProjector, RecentBufferPool

class DualBranchGRUVerifier(nn.Module):
    def __init__(
        self,
        num_classes=3,
        crop_feat_dim=256,
        geom_feat_dim=64,
        app_hidden=256,
        geo_hidden=128,
        k_recent=12,
        repvit_name='repvit_m0',
        pretrained_backbone=True,
        dropout=0.2,
        use_appearance=True,
        use_geometry=True,
        use_recent_pooling=True,
        geom_zero_indices=None,
    ):
        super().__init__()
        if not use_appearance and not use_geometry:
            use_appearance = True
            use_geometry = True
        self.use_appearance = bool(use_appearance)
        self.use_geometry = bool(use_geometry)
        self.use_recent_pooling = bool(use_recent_pooling)
        zero_indices = tuple(sorted({int(index) for index in (geom_zero_indices or [])}))
        if any(index < 0 or index >= 18 for index in zero_indices):
            raise ValueError(f"geom_zero_indices must be within [0, 17], got {zero_indices}")
        self.geom_zero_indices = zero_indices
        self.app_hidden_dim = int(app_hidden)
        self.geo_hidden_dim = int(geo_hidden)
        self.crop_encoder = RepViTEncoder(repvit_name, pretrained_backbone, crop_feat_dim)
        self.geom_proj = GeomProjector(18, geom_feat_dim)
        self.app_gru = nn.GRU(crop_feat_dim, app_hidden, num_layers=1, batch_first=True)
        self.geo_gru = nn.GRU(geom_feat_dim, geo_hidden, num_layers=1, batch_first=True)
        self.app_recent = RecentBufferPool(k_recent)
        self.geo_recent = RecentBufferPool(k_recent)
        fusion_dim = app_hidden + geo_hidden
        if self.use_recent_pooling:
            fusion_dim += app_hidden + geo_hidden
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, crops, geom, lengths):
        B, T, C, H, W = crops.shape
        if self.use_appearance:
            x = crops.view(B * T, C, H, W)
            app_feat = self.crop_encoder(x).view(B, T, -1)
            packed_app = pack_padded_sequence(app_feat, lengths.cpu(), batch_first=True, enforce_sorted=False)
            packed_app_out, app_hn = self.app_gru(packed_app)
            app_out, _ = pad_packed_sequence(packed_app_out, batch_first=True, total_length=T)
            app_long = app_hn[-1]
            app_recent = self.app_recent(app_out, lengths) if self.use_recent_pooling else None
        else:
            app_long = torch.zeros(B, self.app_hidden_dim, device=crops.device, dtype=crops.dtype)
            app_recent = torch.zeros(B, self.app_hidden_dim, device=crops.device, dtype=crops.dtype) if self.use_recent_pooling else None

        if self.use_geometry:
            if self.geom_zero_indices:
                feature_mask = geom.new_ones(18)
                feature_mask[list(self.geom_zero_indices)] = 0
                geom = geom * feature_mask
            geo_feat = self.geom_proj(geom)
            packed_geo = pack_padded_sequence(geo_feat, lengths.cpu(), batch_first=True, enforce_sorted=False)
            packed_geo_out, geo_hn = self.geo_gru(packed_geo)
            geo_out, _ = pad_packed_sequence(packed_geo_out, batch_first=True, total_length=T)
            geo_long = geo_hn[-1]
            geo_recent = self.geo_recent(geo_out, lengths) if self.use_recent_pooling else None
        else:
            geo_long = torch.zeros(B, self.geo_hidden_dim, device=geom.device, dtype=geom.dtype)
            geo_recent = torch.zeros(B, self.geo_hidden_dim, device=geom.device, dtype=geom.dtype) if self.use_recent_pooling else None

        if self.use_recent_pooling:
            fused = torch.cat([app_long, geo_long, app_recent, geo_recent], dim=1)
        else:
            fused = torch.cat([app_long, geo_long], dim=1)
        return self.classifier(fused)
