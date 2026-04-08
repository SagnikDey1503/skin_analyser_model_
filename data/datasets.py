"""PyTorch Dataset classes for all data sources."""

import os
import json
import random
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


# ---------- Shared transforms ----------

def get_train_transform(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_val_transform(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


# ---------- ISGD Dataset ----------

class ISGDDataset(Dataset):
    """Indian Skincare and Grooming Dataset.

    CSV columns (from Attributes.csv):
        image_id, attractive, blurry_image, sharp_jawline, high_cheekbones,
        smiling, bald, receeding_hairline, long_hair, curly_hair, grey_hair,
        black_hair, has_beard, patchy_beard, has_mustache, well_groomed,
        has_makeup, wearing_glasses, wearing_hat, clear_skin, dark_circles,
        oily_skin, thick_eyebrow, big_eyes, big_lips, sharp_nose, adult, old,
        mouth_open, male, double_chin, veil, wrinkle, chubby

    We use: dark_circles, wrinkle, receeding_hairline, oily_skin, clear_skin,
            chubby, double_chin
    """

    # Exact column names from ISGD Attributes.csv
    RELEVANT_COLS = [
        "dark_circles",       # -> under_eye
        "wrinkle",            # -> wrinkles
        "receeding_hairline", # -> hair_health (note: typo in dataset)
        "oily_skin",          # -> skin_quality (worse)
        "clear_skin",         # -> skin_quality (better)
        "chubby",             # -> sagging_volume
        "double_chin",        # -> sagging_volume (auxiliary)
    ]

    LABEL_NAMES = [
        "dark_circles", "wrinkle", "receeding_hairline",
        "oily_skin", "clear_skin", "chubby", "double_chin",
    ]

    def __init__(self, data_dir: str, split: str = "train", transform=None):
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform or (get_train_transform() if split == "train" else get_val_transform())

        self.samples = []
        self.label_columns = self.LABEL_NAMES
        self._load_data()

    def _load_data(self):
        csv_path = self.data_dir / "Attributes.csv"
        img_dir = self.data_dir / "Images"

        if not csv_path.exists():
            print(f"[ISGD] Attributes.csv not found in {self.data_dir}")
            return
        if not img_dir.exists():
            print(f"[ISGD] Images dir not found in {self.data_dir}")
            return

        df = pd.read_csv(csv_path)
        print(f"[ISGD] Loaded {len(df)} rows from Attributes.csv")

        # Verify relevant columns exist
        available = [c for c in self.RELEVANT_COLS if c in df.columns]
        missing = [c for c in self.RELEVANT_COLS if c not in df.columns]
        if missing:
            print(f"[ISGD] Warning: missing columns: {missing}")
        self.label_columns = available
        print(f"[ISGD] Using columns: {available}")

        # Build samples
        all_samples = []
        for _, row in df.iterrows():
            img_name = str(row["image_id"])
            img_path = img_dir / img_name
            if not img_path.exists():
                continue

            labels = {col: float(row[col]) for col in available}
            all_samples.append((str(img_path), labels))

        # Deterministic split
        random.seed(42)
        random.shuffle(all_samples)
        n = len(all_samples)
        train_end = int(0.8 * n)
        val_end = int(0.9 * n)

        if self.split == "train":
            self.samples = all_samples[:train_end]
        elif self.split == "val":
            self.samples = all_samples[train_end:val_end]
        else:
            self.samples = all_samples[val_end:]

        print(f"[ISGD] {self.split}: {len(self.samples)} samples")

        # Print label balance
        if self.samples:
            label_sums = {col: 0 for col in available}
            for _, labels in self.samples:
                for col in available:
                    label_sums[col] += labels[col]
            print(f"[ISGD] Label balance ({self.split}):")
            for col in available:
                pos = label_sums[col]
                print(f"  {col}: {pos:.0f}/{len(self.samples)} ({100*pos/len(self.samples):.1f}%)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, labels = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label_tensor = torch.tensor(
            [labels[col] for col in self.label_columns],
            dtype=torch.float32,
        )

        return {
            "image": image,
            "labels": label_tensor,
            "label_names": self.label_columns,
            "img_path": img_path,
        }


# ---------- FFHQ-Wrinkle Dataset ----------

class FFHQWrinkleDataset(Dataset):
    """FFHQ-Wrinkle dataset for wrinkle segmentation.

    Structure:
        data/manual_wrinkle_masks/XXXXX.png  (1024x1024 grayscale masks)
        data/images/XXXXX.png                (1024x1024 RGB face images)
    """

    def __init__(self, data_dir: str, split: str = "train", transform=None, size=224):
        self.data_dir = Path(data_dir)
        self.split = split
        self.size = size
        self.transform = transform or (get_train_transform(size) if split == "train" else get_val_transform(size))
        self.samples = []
        self._load_data()

    def _load_data(self):
        # Find masks and images
        mask_dir = self.data_dir / "data" / "manual_wrinkle_masks"
        img_dir = self.data_dir / "data" / "images"

        if not mask_dir.exists():
            print(f"[FFHQ-Wrinkle] Mask dir not found: {mask_dir}")
            return
        if not img_dir.exists():
            print(f"[FFHQ-Wrinkle] Image dir not found: {img_dir}")
            return

        mask_files = sorted(mask_dir.glob("*.png"))
        print(f"[FFHQ-Wrinkle] Found {len(mask_files)} masks")

        all_pairs = []
        for mask_path in mask_files:
            img_id = mask_path.stem
            img_path = img_dir / f"{img_id}.png"
            if img_path.exists():
                all_pairs.append((str(img_path), str(mask_path)))

        print(f"[FFHQ-Wrinkle] Found {len(all_pairs)} image-mask pairs")

        if not all_pairs:
            print("[FFHQ-Wrinkle] No pairs found. FFHQ images may still be downloading.")
            return

        # Split
        random.seed(42)
        random.shuffle(all_pairs)
        n = len(all_pairs)
        train_end = int(0.8 * n)
        val_end = int(0.9 * n)

        if self.split == "train":
            self.samples = all_pairs[:train_end]
        elif self.split == "val":
            self.samples = all_pairs[train_end:val_end]
        else:
            self.samples = all_pairs[val_end:]

        print(f"[FFHQ-Wrinkle] {self.split}: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.transform:
            image = self.transform(image)

        # Resize mask to input size
        mask = mask.resize((self.size, self.size), Image.NEAREST)
        mask_tensor = torch.from_numpy(np.array(mask)).float() / 255.0

        # Patch-level mask for auxiliary supervision (grid matches DINOv2 patch_size=14)
        grid = self.size // 14
        patch_size_px = self.size // grid
        mask_np = np.array(mask.resize((self.size, self.size), Image.NEAREST)) / 255.0
        patch_mask = torch.zeros(grid, grid)
        for i in range(grid):
            for j in range(grid):
                patch = mask_np[i*patch_size_px:(i+1)*patch_size_px, j*patch_size_px:(j+1)*patch_size_px]
                patch_mask[i, j] = float(patch.mean() > 0.1)

        return {
            "image": image,
            "mask": mask_tensor,
            "patch_mask": patch_mask,
            "img_path": img_path,
        }


# ---------- Acne-DET Dataset ----------

class AcneDetDataset(Dataset):
    """Acne detection dataset from Roboflow (YOLOv8 format).

    Structure:
        {train,valid,test}/images/*.jpg
        {train,valid,test}/labels/*.txt (YOLO format: cls cx cy w h)

    Classes: nodules_and_cysts, papules, pustules, whitehead_and_blackhead
    """

    def __init__(self, data_dir: str, split: str = "train", transform=None, size=224):
        self.data_dir = Path(data_dir)
        self.split = split
        self.size = size
        self.transform = transform or (get_train_transform(size) if split == "train" else get_val_transform(size))
        self.samples = []
        self._load_data()

    def _load_data(self):
        split_map = {"train": "train", "val": "valid", "test": "test"}
        split_name = split_map.get(self.split, self.split)

        img_dir = self.data_dir / split_name / "images"
        label_dir = self.data_dir / split_name / "labels"

        if not img_dir.exists():
            print(f"[Acne-DET] Image dir not found: {img_dir}")
            return

        img_files = sorted(
            list(img_dir.glob("*.jpg")) +
            list(img_dir.glob("*.png")) +
            list(img_dir.glob("*.jpeg"))
        )

        for img_path in img_files:
            label_path = label_dir / (img_path.stem + ".txt")
            boxes = []
            if label_path.exists():
                with open(label_path) as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls = int(parts[0])
                            cx, cy, w, h = map(float, parts[1:5])
                            boxes.append([cls, cx, cy, w, h])

            severity = self._compute_severity(boxes)
            self.samples.append((str(img_path), boxes, severity))

        print(f"[Acne-DET] {self.split}: {len(self.samples)} samples")

        if self.samples:
            severities = [s[2] for s in self.samples]
            box_counts = [len(s[1]) for s in self.samples]
            print(f"[Acne-DET] Severity: mean={np.mean(severities):.2f}, min={np.min(severities):.2f}, max={np.max(severities):.2f}")
            print(f"[Acne-DET] Box count: mean={np.mean(box_counts):.1f}, max={np.max(box_counts)}")

    def _compute_severity(self, boxes) -> float:
        """Heuristic severity from detection boxes."""
        if not boxes:
            return 1.0

        count = len(boxes)
        avg_size = np.mean([b[3] * b[4] for b in boxes])
        total_area = sum(b[3] * b[4] for b in boxes)

        # Class weights: nodules/cysts (0) are more severe
        class_weights = {0: 3.0, 1: 2.0, 2: 2.0, 3: 1.0}
        weighted_count = sum(class_weights.get(b[0], 1.0) for b in boxes)

        count_score = min(weighted_count / 20.0, 1.0)
        size_score = min(avg_size / 0.05, 1.0)
        area_score = min(total_area / 0.15, 1.0)

        raw_score = 0.5 * count_score + 0.25 * size_score + 0.25 * area_score
        severity = 1.0 + raw_score * 4.0
        return round(severity, 2)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, boxes, severity = self.samples[idx]

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        # Max 50 boxes
        box_tensor = torch.zeros(50, 5)
        num_boxes = min(len(boxes), 50)
        for i in range(num_boxes):
            box_tensor[i] = torch.tensor(boxes[i])

        # Patch-level heatmap (grid matches DINOv2 patch_size=14)
        grid = self.size // 14
        patch_heatmap = torch.zeros(grid, grid)
        for b in boxes:
            _, cx, cy, w, h = b
            px = int(cx * grid)
            py = int(cy * grid)
            pw = max(1, int(w * grid))
            ph = max(1, int(h * grid))
            x1 = max(0, px - pw // 2)
            y1 = max(0, py - ph // 2)
            x2 = min(grid, px + pw // 2 + 1)
            y2 = min(grid, py + ph // 2 + 1)
            patch_heatmap[y1:y2, x1:x2] = 1.0

        return {
            "image": image,
            "boxes": box_tensor,
            "num_boxes": num_boxes,
            "severity": torch.tensor(severity, dtype=torch.float32),
            "patch_heatmap": patch_heatmap,
            "img_path": img_path,
        }
