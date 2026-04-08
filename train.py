"""Main training script."""

import yaml
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from data.datasets import ISGDDataset, FFHQWrinkleDataset, AcneDetDataset
from models.face_analyzer import FaceAnalyzer
from training.trainer import Trainer
from utils.device import get_device


def load_config(path="configs/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    cfg = load_config()
    device = get_device()
    print(f"Device: {device}")

    data_root = Path("datasets_raw")
    bs_cls = cfg["training_isgd"]["batch_size"]
    bs_wrk = cfg["training_wrinkle"]["batch_size"]
    bs_acn = cfg["training_acne"]["batch_size"]
    nw = 8

    # ---- Load ALL datasets first ----
    print("\n--- Loading datasets ---")
    loaders = {}

    # ISGD
    isgd_dir = data_root / "isgd"
    if isgd_dir.exists():
        isgd_tr = ISGDDataset(str(isgd_dir), "train")
        isgd_va = ISGDDataset(str(isgd_dir), "val")
        isgd_te = ISGDDataset(str(isgd_dir), "test")
        if len(isgd_tr) > 0:
            loaders["cls_tr"] = DataLoader(isgd_tr, bs_cls, shuffle=True, num_workers=nw, pin_memory=True, drop_last=True, persistent_workers=True)
            loaders["cls_va"] = DataLoader(isgd_va, bs_cls, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
            loaders["cls_te"] = DataLoader(isgd_te, bs_cls, shuffle=False, num_workers=4, pin_memory=True)

    # FFHQ-Wrinkle
    ffhq_dir = data_root / "ffhq_wrinkle"
    if ffhq_dir.exists():
        wrk_tr = FFHQWrinkleDataset(str(ffhq_dir), "train")
        wrk_va = FFHQWrinkleDataset(str(ffhq_dir), "val")
        if len(wrk_tr) > 0:
            loaders["wrk_tr"] = DataLoader(wrk_tr, bs_wrk, shuffle=True, num_workers=nw, pin_memory=True, drop_last=True, persistent_workers=True)
            loaders["wrk_va"] = DataLoader(wrk_va, bs_wrk, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    # Acne-DET
    acne_dir = data_root / "acne_det"
    if acne_dir.exists():
        acn_tr = AcneDetDataset(str(acne_dir), "train")
        acn_va = AcneDetDataset(str(acne_dir), "val")
        if len(acn_tr) > 0:
            loaders["acn_tr"] = DataLoader(acn_tr, bs_acn, shuffle=True, num_workers=nw, pin_memory=True, drop_last=True, persistent_workers=True)
            loaders["acn_va"] = DataLoader(acn_va, bs_acn, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    # Verify all datasets loaded
    print("\n--- Dataset summary ---")
    for k, v in loaders.items():
        print(f"  {k}: {len(v.dataset)} samples, {len(v)} batches")

    required = ["cls_tr", "cls_va", "acn_tr", "acn_va"]
    missing = [k for k in required if k not in loaders]
    if missing:
        print(f"ERROR: Missing required loaders: {missing}")
        return

    # Determine n_labels
    sample = isgd_tr[0]
    n_labels = sample["labels"].shape[0]
    print(f"\nISGD labels: {n_labels} -> {sample['label_names']}")

    # ---- Create model ----
    print("\n--- Creating model ---")
    model = FaceAnalyzer(
        backbone_name=cfg["model"]["backbone"],
        n_isgd_labels=n_labels,
        input_size=cfg["model"]["input_size"],
    )

    trainer = Trainer(model, device, cfg["logging"]["tensorboard_dir"], cfg["logging"]["save_dir"])

    # ---- Train all phases ----
    if "cls_tr" in loaders:
        trainer.train_classification(loaders["cls_tr"], loaders["cls_va"], cfg["training_isgd"])

    if "wrk_tr" in loaders:
        trainer.train_wrinkle(loaders["wrk_tr"], loaders["wrk_va"], cfg["training_wrinkle"])
    else:
        print("\nSkipping wrinkle training (no data)")

    if "acn_tr" in loaders:
        trainer.train_acne(loaders["acn_tr"], loaders["acn_va"], cfg["training_acne"])

    # Save + eval
    trainer.load_best()
    trainer.save_all()
    print("\nTRAINING COMPLETE")


if __name__ == "__main__":
    main()
