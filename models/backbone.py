"""DINOv2 backbone for feature extraction. Swap to DINOv3 when weights are available."""

import torch
import torch.nn as nn

# Pin hub revision: dinov2 `main` uses PEP604 unions (`float | None`) that require Python 3.10+.
_DINOV2_HUB_REV = "b48308a394a04ccb9c4dd3a1f0a4daa1ce0579b8"


class DINOBackbone(nn.Module):
    """Frozen DINOv2 ViT-L backbone. Outputs patch tokens only (no CLS)."""

    def __init__(self, model_name: str = "dinov2_vitl14_reg"):
        super().__init__()
        repo = f"facebookresearch/dinov2:{_DINOV2_HUB_REV}"
        # Commit SHAs are not listed as branches/tags; hub would reject ref without this flag.
        self.model = torch.hub.load(
            repo, model_name, trust_repo=True, skip_validation=True
        )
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
