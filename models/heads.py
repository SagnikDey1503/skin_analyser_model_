"""Task-specific heads for face analysis."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPool(nn.Module):
    """Single learned query attending over patch tokens."""

    def __init__(self, dim, heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        q = self.q.expand(x.shape[0], -1, -1)
        out, _ = self.attn(q, x, x)
        return self.norm(out.squeeze(1))


class ClassificationHead(nn.Module):
    """Binary classification head for ISGD labels. Logits -> sigmoid -> scale to 1-5."""

    def __init__(self, dim, n_labels, hidden=512):
        super().__init__()
        self.pool = AttentionPool(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden // 2, n_labels),
        )

    def forward(self, patches):
        return self.mlp(self.pool(patches))

    def severity(self, patches):
        return 1.0 + torch.sigmoid(self.forward(patches)) * 4.0


class WrinkleSegHead(nn.Module):
    """Wrinkle segmentation: patches -> pixel mask + patch-level aux."""

    def __init__(self, dim, grid, out_size=224):
        super().__init__()
        self.grid = grid
        self.out_size = out_size
        self.proj = nn.Sequential(nn.Linear(dim, 256), nn.GELU())
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.GELU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.GELU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 1, 3, 1, 1),
        )
        self.patch_head = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, patches):
        B = patches.shape[0]
        x = self.proj(patches).transpose(1, 2).reshape(B, 256, self.grid, self.grid)
        mask = self.decoder(x)
        mask = F.interpolate(mask, self.out_size, mode="bilinear", align_corners=False)
        patch_pred = self.patch_head(patches).reshape(B, self.grid, self.grid)
        return mask, patch_pred

    def severity(self, patches):
        mask, _ = self.forward(patches)
        coverage = torch.sigmoid(mask).mean(dim=(1, 2, 3))
        return 1.0 + torch.clamp(coverage / 0.15, 0, 1) * 4.0


class AcneDetHead(nn.Module):
    """Acne detection: patch-level objectness + global severity."""

    def __init__(self, dim, grid):
        super().__init__()
        self.grid = grid
        self.obj_head = nn.Sequential(
            nn.Linear(dim, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1),
        )
        self.sev_pool = AttentionPool(dim)
        self.sev_head = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 1), nn.Sigmoid())

    def forward(self, patches):
        B = patches.shape[0]
        obj = self.obj_head(patches).reshape(B, self.grid, self.grid)
        sev = 1.0 + self.sev_head(self.sev_pool(patches)) * 4.0
        return obj, sev

    def severity(self, patches):
        _, sev = self.forward(patches)
        return sev.squeeze(-1)
