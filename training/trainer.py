"""Training loops for all heads."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class Trainer:
    def __init__(self, model, device, log_dir="runs", save_dir="checkpoints"):
        self.model = model.to(device)
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def _make_optimizer(self, params, cfg):
        return torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])

    def _make_scheduler(self, opt, cfg):
        warmup = torch.optim.lr_scheduler.LinearLR(opt, 0.1, total_iters=cfg["warmup_epochs"])
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cfg["num_epochs"] - cfg["warmup_epochs"], eta_min=1e-6
        )
        return torch.optim.lr_scheduler.SequentialLR(opt, [warmup, cosine], [cfg["warmup_epochs"]])

    def _plot(self, train_l, val_l, name, train_a=None, val_a=None):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(train_l, label="train"); ax.plot(val_l, label="val")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title(name); ax.legend(); ax.grid(True)
        plt.tight_layout(); plt.savefig(self.save_dir / f"{name}_curves.png", dpi=150); plt.close()

    # ---- Phase 1: ISGD Classification ----
    def train_classification(self, train_dl, val_dl, cfg):
        print("\n" + "=" * 50 + "\nPHASE 1: Classification (ISGD)\n" + "=" * 50)
        writer = SummaryWriter(str(self.log_dir / "cls"))
        params = list(self.model.cls_head.parameters())
        opt = self._make_optimizer(params, cfg)
        sched = self._make_scheduler(opt, cfg)
        smooth = cfg.get("label_smoothing", 0.1)
        loss_fn = nn.BCEWithLogitsLoss()
        best_val = float("inf")
        tl, vl = [], []

        for ep in range(cfg["num_epochs"]):
            self.model.cls_head.train()
            ep_loss, correct, total = 0, 0, 0
            for batch in train_dl:
                imgs = batch["image"].to(self.device)
                labels = batch["labels"].to(self.device)
                labels_s = labels * (1 - smooth) + 0.5 * smooth
                with torch.no_grad():
                    p = self.model.extract(imgs)
                logits = self.model.forward_cls(p)
                loss = loss_fn(logits, labels_s)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                ep_loss += loss.item()
                correct += ((torch.sigmoid(logits) > 0.5).float() == labels).sum().item()
                total += labels.numel()
            sched.step()
            tl.append(ep_loss / len(train_dl))
            ta = correct / max(total, 1)

            # Val
            self.model.cls_head.eval()
            vloss, vc, vt = 0, 0, 0
            with torch.no_grad():
                for batch in val_dl:
                    imgs = batch["image"].to(self.device)
                    labels = batch["labels"].to(self.device)
                    p = self.model.extract(imgs)
                    logits = self.model.forward_cls(p)
                    vloss += loss_fn(logits, labels).item()
                    vc += ((torch.sigmoid(logits) > 0.5).float() == labels).sum().item()
                    vt += labels.numel()
            vl.append(vloss / len(val_dl))
            va = vc / max(vt, 1)
            writer.add_scalars("Loss", {"train": tl[-1], "val": vl[-1]}, ep)
            print(f"  Ep {ep+1}/{cfg['num_epochs']} | TL={tl[-1]:.4f} VL={vl[-1]:.4f} TA={ta:.4f} VA={va:.4f}")
            if vl[-1] < best_val:
                best_val = vl[-1]
                torch.save(self.model.cls_head.state_dict(), self.save_dir / "best_cls.pt")
                print(f"    -> saved (val_loss={vl[-1]:.4f})")
        writer.close(); self._plot(tl, vl, "classification")

    # ---- Phase 2: Wrinkle Segmentation ----
    def train_wrinkle(self, train_dl, val_dl, cfg):
        print("\n" + "=" * 50 + "\nPHASE 2: Wrinkle Segmentation\n" + "=" * 50)
        writer = SummaryWriter(str(self.log_dir / "wrinkle"))
        params = list(self.model.wrinkle_head.parameters())
        opt = self._make_optimizer(params, cfg)
        sched = self._make_scheduler(opt, cfg)
        best_val = float("inf")
        tl, vl = [], []

        for ep in range(cfg["num_epochs"]):
            self.model.wrinkle_head.train()
            ep_loss = 0
            for batch in train_dl:
                imgs = batch["image"].to(self.device)
                mask = batch["mask"].to(self.device)
                pmask = batch["patch_mask"].to(self.device)
                with torch.no_grad():
                    p = self.model.extract(imgs)
                pred_mask, pred_patch = self.model.forward_wrinkle(p)
                bce = F.binary_cross_entropy_with_logits(pred_mask.squeeze(1), mask)
                # dice
                pm = torch.sigmoid(pred_mask.squeeze(1)).reshape(-1)
                tm = mask.reshape(-1)
                dice = 1 - (2 * (pm * tm).sum() + 1) / (pm.sum() + tm.sum() + 1)
                patch_loss = F.binary_cross_entropy_with_logits(pred_patch, pmask)
                loss = bce + dice + 0.5 * patch_loss
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                ep_loss += loss.item()
            sched.step()
            tl.append(ep_loss / len(train_dl))

            # Val
            self.model.wrinkle_head.eval()
            vloss = 0
            with torch.no_grad():
                for batch in val_dl:
                    imgs = batch["image"].to(self.device)
                    mask = batch["mask"].to(self.device)
                    pmask = batch["patch_mask"].to(self.device)
                    p = self.model.extract(imgs)
                    pm2, pp2 = self.model.forward_wrinkle(p)
                    bce = F.binary_cross_entropy_with_logits(pm2.squeeze(1), mask)
                    vloss += bce.item()
            vl.append(vloss / len(val_dl))
            writer.add_scalars("Loss", {"train": tl[-1], "val": vl[-1]}, ep)
            print(f"  Ep {ep+1}/{cfg['num_epochs']} | TL={tl[-1]:.4f} VL={vl[-1]:.4f}")
            if vl[-1] < best_val:
                best_val = vl[-1]
                torch.save(self.model.wrinkle_head.state_dict(), self.save_dir / "best_wrinkle.pt")
                print(f"    -> saved (val_loss={vl[-1]:.4f})")
        writer.close(); self._plot(tl, vl, "wrinkle")

    # ---- Phase 3: Acne Detection ----
    def train_acne(self, train_dl, val_dl, cfg):
        print("\n" + "=" * 50 + "\nPHASE 3: Acne Detection\n" + "=" * 50)
        writer = SummaryWriter(str(self.log_dir / "acne"))
        params = list(self.model.acne_head.parameters())
        opt = self._make_optimizer(params, cfg)
        sched = self._make_scheduler(opt, cfg)
        best_val = float("inf")
        tl, vl = [], []

        for ep in range(cfg["num_epochs"]):
            self.model.acne_head.train()
            ep_loss = 0
            for batch in train_dl:
                imgs = batch["image"].to(self.device)
                sev = batch["severity"].to(self.device)
                hmap = batch["patch_heatmap"].to(self.device)
                with torch.no_grad():
                    p = self.model.extract(imgs)
                obj, pred_sev = self.model.forward_acne(p)
                # focal loss for objectness
                bce = F.binary_cross_entropy_with_logits(obj, hmap, reduction="none")
                pt = torch.exp(-bce)
                obj_loss = (0.25 * (1 - pt) ** 2 * bce).mean()
                sev_loss = F.smooth_l1_loss(pred_sev.squeeze(-1), sev)
                loss = obj_loss + 2.0 * sev_loss
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                ep_loss += loss.item()
            sched.step()
            tl.append(ep_loss / len(train_dl))

            # Val
            self.model.acne_head.eval()
            vloss = 0
            with torch.no_grad():
                for batch in val_dl:
                    imgs = batch["image"].to(self.device)
                    sev = batch["severity"].to(self.device)
                    hmap = batch["patch_heatmap"].to(self.device)
                    p = self.model.extract(imgs)
                    obj, pred_sev = self.model.forward_acne(p)
                    bce = F.binary_cross_entropy_with_logits(obj, hmap, reduction="none")
                    pt = torch.exp(-bce)
                    vloss += ((0.25 * (1 - pt) ** 2 * bce).mean() + 2.0 * F.smooth_l1_loss(pred_sev.squeeze(-1), sev)).item()
            vl.append(vloss / len(val_dl))
            writer.add_scalars("Loss", {"train": tl[-1], "val": vl[-1]}, ep)
            print(f"  Ep {ep+1}/{cfg['num_epochs']} | TL={tl[-1]:.4f} VL={vl[-1]:.4f}")
            if vl[-1] < best_val:
                best_val = vl[-1]
                torch.save(self.model.acne_head.state_dict(), self.save_dir / "best_acne.pt")
                print(f"    -> saved (val_loss={vl[-1]:.4f})")
        writer.close(); self._plot(tl, vl, "acne")

    def save_all(self):
        torch.save({
            "cls": self.model.cls_head.state_dict(),
            "wrinkle": self.model.wrinkle_head.state_dict(),
            "acne": self.model.acne_head.state_dict(),
        }, self.save_dir / "face_analyzer_full.pt")
        print(f"Saved full model to {self.save_dir / 'face_analyzer_full.pt'}")

    def load_best(self):
        for name, head in [("cls", self.model.cls_head), ("wrinkle", self.model.wrinkle_head), ("acne", self.model.acne_head)]:
            p = self.save_dir / f"best_{name}.pt"
            if p.exists():
                head.load_state_dict(torch.load(p, map_location=self.device, weights_only=True))
                print(f"Loaded best {name} head")
