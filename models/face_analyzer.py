"""Complete face analysis model: backbone + all heads."""

import torch
import torch.nn as nn
from .backbone import DINOBackbone
from .heads import ClassificationHead, WrinkleSegHead, AcneDetHead


class FaceAnalyzer(nn.Module):
    FEATURE_NAMES = [
        "active_acne", "acne_scars", "skin_quality", "pigmentation",
        "wrinkles", "sagging_volume", "under_eye", "hair_health",
    ]

    def __init__(self, backbone_name="dinov2_vitl14_reg", n_isgd_labels=7, input_size=224):
        super().__init__()
        self.backbone = DINOBackbone(backbone_name)
        D = self.backbone.embed_dim
        G = self.backbone.grid_size

        self.cls_head = ClassificationHead(D, n_isgd_labels)
        self.wrinkle_head = WrinkleSegHead(D, G, input_size)
        self.acne_head = AcneDetHead(D, G)

    def extract(self, x):
        return self.backbone(x)

    def forward_cls(self, p):
        return self.cls_head(p)

    def forward_wrinkle(self, p):
        return self.wrinkle_head(p)

    def forward_acne(self, p):
        return self.acne_head(p)

    @torch.no_grad()
    def predict_all(self, x):
        self.eval()
        p = self.extract(x)
        dev = x.device

        cls_sev = self.cls_head.severity(p)       # (B, 7)
        wrinkle_mask, _ = self.wrinkle_head(p)
        wrinkle_sev = self.wrinkle_head.severity(p)
        acne_obj, acne_sev = self.acne_head(p)

        # ISGD cols: dark_circles(0), wrinkle(1), receeding_hairline(2),
        #            oily_skin(3), clear_skin(4), chubby(5), double_chin(6)
        N = cls_sev.shape[1]
        oily = cls_sev[:, 3] if N > 3 else torch.full((x.shape[0],), 2.5, device=dev)
        clear = cls_sev[:, 4] if N > 4 else torch.full((x.shape[0],), 2.5, device=dev)
        skin_q = torch.clamp((oily + 6.0 - clear) / 2.0, 1.0, 5.0)

        chubby = cls_sev[:, 5] if N > 5 else torch.full((x.shape[0],), 2.5, device=dev)
        dchin = cls_sev[:, 6] if N > 6 else torch.full((x.shape[0],), 2.5, device=dev)
        sagging = torch.clamp((chubby + dchin) / 2.0, 1.0, 5.0)

        return {
            "active_acne": acne_sev,
            "acne_scars": torch.full((x.shape[0],), 2.5, device=dev),
            "skin_quality": skin_q,
            "pigmentation": torch.full((x.shape[0],), 2.5, device=dev),
            "wrinkles": (cls_sev[:, 1] + wrinkle_sev) / 2 if N > 1 else wrinkle_sev,
            "sagging_volume": sagging,
            "under_eye": cls_sev[:, 0] if N > 0 else torch.full((x.shape[0],), 2.5, device=dev),
            "hair_health": cls_sev[:, 2] if N > 2 else torch.full((x.shape[0],), 2.5, device=dev),
            "wrinkle_mask": torch.sigmoid(wrinkle_mask),
            "acne_objectness": torch.sigmoid(acne_obj),
        }
