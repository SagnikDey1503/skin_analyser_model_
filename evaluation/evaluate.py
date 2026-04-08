"""Evaluation metrics and visualization."""

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error,
    accuracy_score, confusion_matrix, classification_report
)


def evaluate_classification(model, dataloader, device, save_dir="checkpoints"):
    """Evaluate classification head on ISGD data."""
    save_dir = Path(save_dir)
    model.eval()

    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"].to(device)
            labels = batch["labels"].to(device)
            patch_tokens = model.extract_features(images)
            logits = model.forward_classification(patch_tokens)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            all_labels.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    all_labels = np.concatenate(all_labels, axis=0)
    all_preds = np.concatenate(all_preds, axis=0)
    all_probs = np.concatenate(all_probs, axis=0)

    # Per-label metrics
    label_names = batch["label_names"]
    print("\n" + "=" * 60)
    print("CLASSIFICATION EVALUATION")
    print("=" * 60)

    for i, name in enumerate(label_names):
        acc = accuracy_score(all_labels[:, i], all_preds[:, i])
        print(f"  {name}: Accuracy = {acc:.4f}")

    # Overall accuracy
    overall_acc = accuracy_score(all_labels.flatten(), all_preds.flatten())
    print(f"\n  Overall Accuracy: {overall_acc:.4f}")

    # Severity distribution (simulated from logits)
    severity_scores = 1.0 + all_probs * 4.0
    print("\n  Severity Score Distribution (from logits):")
    for i, name in enumerate(label_names):
        scores = severity_scores[:, i]
        print(f"    {name}: mean={scores.mean():.2f}, std={scores.std():.2f}, "
              f"min={scores.min():.2f}, max={scores.max():.2f}")

    # Plot severity distributions
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for i, (ax, name) in enumerate(zip(axes.flatten(), label_names)):
        ax.hist(severity_scores[:, i], bins=20, edgecolor="black", alpha=0.7)
        ax.set_title(f"{name} Severity Distribution")
        ax.set_xlabel("Severity (1-5)")
        ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(save_dir / "classification_severity_dist.png", dpi=150)
    plt.close()

    return {
        "overall_accuracy": overall_acc,
        "severity_scores": severity_scores,
        "labels": all_labels,
        "probs": all_probs,
    }


def evaluate_wrinkle_segmentation(model, dataloader, device, save_dir="checkpoints"):
    """Evaluate wrinkle segmentation head."""
    save_dir = Path(save_dir)
    model.eval()

    all_iou = []
    all_dice = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            patch_tokens = model.extract_features(images)
            pred_mask, _ = model.forward_wrinkle(patch_tokens)
            pred_binary = (torch.sigmoid(pred_mask.squeeze(1)) > 0.5).float()

            # IoU and Dice
            for i in range(images.shape[0]):
                pred = pred_binary[i].cpu().numpy()
                gt = masks[i].cpu().numpy()
                intersection = (pred * gt).sum()
                union = pred.sum() + gt.sum() - intersection

                iou = intersection / max(union, 1e-6)
                dice = 2 * intersection / max(pred.sum() + gt.sum(), 1e-6)
                all_iou.append(iou)
                all_dice.append(dice)

    mean_iou = np.mean(all_iou) if all_iou else 0
    mean_dice = np.mean(all_dice) if all_dice else 0

    print("\n" + "=" * 60)
    print("WRINKLE SEGMENTATION EVALUATION")
    print("=" * 60)
    print(f"  Mean IoU:  {mean_iou:.4f}")
    print(f"  Mean Dice: {mean_dice:.4f}")

    return {"mean_iou": mean_iou, "mean_dice": mean_dice}


def evaluate_acne_detection(model, dataloader, device, save_dir="checkpoints"):
    """Evaluate acne detection head."""
    save_dir = Path(save_dir)
    model.eval()

    severity_preds = []
    severity_targets = []

    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"].to(device)
            severity = batch["severity"].to(device)
            patch_tokens = model.extract_features(images)
            _, _, pred_severity = model.forward_acne(patch_tokens)
            severity_preds.append(pred_severity.squeeze(-1).cpu().numpy())
            severity_targets.append(severity.cpu().numpy())

    severity_preds = np.concatenate(severity_preds)
    severity_targets = np.concatenate(severity_targets)

    mae = mean_absolute_error(severity_targets, severity_preds)
    rmse = np.sqrt(mean_squared_error(severity_targets, severity_preds))
    corr = np.corrcoef(severity_targets, severity_preds)[0, 1] if len(severity_preds) > 1 else 0

    print("\n" + "=" * 60)
    print("ACNE DETECTION EVALUATION")
    print("=" * 60)
    print(f"  Severity MAE:  {mae:.4f}")
    print(f"  Severity RMSE: {rmse:.4f}")
    print(f"  Correlation:   {corr:.4f}")

    # Plot predicted vs actual severity
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(severity_targets, severity_preds, alpha=0.5)
    ax.plot([1, 5], [1, 5], "r--", label="Perfect")
    ax.set_xlabel("Target Severity")
    ax.set_ylabel("Predicted Severity")
    ax.set_title("Acne Severity: Predicted vs Target")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(save_dir / "acne_severity_scatter.png", dpi=150)
    plt.close()

    return {"mae": mae, "rmse": rmse, "correlation": corr}


def run_full_evaluation(model, isgd_loader, wrinkle_loader, acne_loader, device, save_dir="checkpoints"):
    """Run evaluation on all tasks."""
    results = {}

    if isgd_loader and len(isgd_loader.dataset) > 0:
        results["classification"] = evaluate_classification(model, isgd_loader, device, save_dir)

    if wrinkle_loader and len(wrinkle_loader.dataset) > 0:
        results["wrinkle"] = evaluate_wrinkle_segmentation(model, wrinkle_loader, device, save_dir)

    if acne_loader and len(acne_loader.dataset) > 0:
        results["acne"] = evaluate_acne_detection(model, acne_loader, device, save_dir)

    return results
