"""DINOv2 backbone for feature extraction. Swap to DINOv3 when weights are available."""

import torch
import torch.nn as nn


class DINOBackbone(nn.Module):
    """Frozen DINOv2 ViT-L backbone. Outputs patch tokens only (no CLS)."""

    def __init__(self, model_name: str = "dinov2_vitl14_reg"):
        super().__init__()
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.embed_dim = self.model.embed_dim
        self.patch_size = self.model.patch_size
        self.grid_size = 224 // self.patch_size  # 16 for patch_size=14

    @torch.no_grad()
    def forward(self, x):
        feats = self.model.forward_features(x)
        return feats["x_norm_patchtokens"]  # (B, N, D)
