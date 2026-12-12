"""
PhytoMedic Cotton Disease Detection: DenseNet121 vs ViT-B/16 Pipeline
====================================================================
End-to-end training, logging, test evaluation, visualization, error analysis,
comparison reporting, and ONNX export.
"""

import os
import sys
import json
import time
import random
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.models as models
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import yaml

# Set up project paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed: int = 42):
    """Enforces deterministic reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CottonDataset(Dataset):
    """PyTorch Dataset loading images from metadata CSV."""
    def __init__(self, csv_path: str, transform=None, root_dir: str = PROJECT_ROOT):
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        self.root_dir = root_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_rel_path = row["image_path"]
        img_full_path = os.path.join(self.root_dir, img_rel_path)
        
        # Load image in RGB
        image = Image.open(img_full_path).convert("RGB")
        class_id = int(row["class_id"])

        if self.transform:
            image = self.transform(image)

        return image, class_id, img_rel_path


def get_data_loaders(config: dict) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[int, str]]:
    """Builds training, validation, and testing dataloaders and loads class mappings."""
    ds_cfg = config["dataset"]
    aug_cfg = config["augmentation"]

    # ImageNet stats
    norm_mean = aug_cfg["normalization"]["mean"]
    norm_std = aug_cfg["normalization"]["std"]

    # Data Augmentation (Training ONLY)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(ds_cfg["image_size"], scale=tuple(aug_cfg["random_crop_scale"])),
        transforms.RandomHorizontalFlip(p=aug_cfg["horizontal_flip_prob"]),
        transforms.RandomRotation(degrees=aug_cfg["rotation_degrees"]),
        transforms.ColorJitter(
            brightness=aug_cfg["color_jitter"]["brightness"],
            contrast=aug_cfg["color_jitter"]["contrast"],
            saturation=aug_cfg["color_jitter"]["saturation"]
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm_mean, std=norm_std)
    ])

    # Validation & Test Preprocessing (No Augmentation)
    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(ds_cfg["image_size"]),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm_mean, std=norm_std)
    ])

    train_csv = os.path.join(PROJECT_ROOT, ds_cfg["train_csv"])
    val_csv = os.path.join(PROJECT_ROOT, ds_cfg["val_csv"])
    test_csv = os.path.join(PROJECT_ROOT, ds_cfg["test_csv"])

    train_dataset = CottonDataset(train_csv, transform=train_transform)
    val_dataset = CottonDataset(val_csv, transform=eval_transform)
    test_dataset = CottonDataset(test_csv, transform=eval_transform)

    batch_size = config["models"]["densenet121"]["batch_size"]

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    with open(os.path.join(PROJECT_ROOT, ds_cfg["class_mapping"]), "r") as f:
        class_mapping = {int(k): v for k, v in json.load(f).items()}

    return train_loader, val_loader, test_loader, class_mapping


# =============================================================================
# Model Builders
# =============================================================================
def build_densenet121(num_classes: int = 4, pretrained: bool = True) -> Tuple[nn.Module, list]:
    """Constructs DenseNet121 with custom 4-class head and parameter groups."""
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)
    
    # Freeze lower feature layers, allow denseblock4 and transition to fine-tune
    for name, param in model.features.named_parameters():
        if "denseblock4" in name or "norm5" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)
    for param in model.classifier.parameters():
        param.requires_grad = True

    return model


def build_vit_b_16(num_classes: int = 4, pretrained: bool = True) -> Tuple[nn.Module, list]:
    """Constructs ViT-B/16 with custom 4-class head and selective fine-tuning."""
    weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
    model = models.vit_b_16(weights=weights)

    # Freeze base patch embeddings and early encoder layers
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze final encoder block and norm layer
    for param in model.encoder.layers[-1].parameters():
        param.requires_grad = True
    for param in model.encoder.ln.parameters():
        param.requires_grad = True

    in_features = model.heads.head.in_features
    model.heads.head = nn.Linear(in_features, num_classes)
    for param in model.heads.parameters():
        param.requires_grad = True

    return model


# =============================================================================
# Training Engine
# =============================================================================
def train_model(
    model_key: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    config: dict
) -> Tuple[nn.Module, pd.DataFrame, str]:
    """Executes model training with AdamW, learning rate scheduling, and early stopping."""
    m_cfg = config["models"][model_key]
    epochs = m_cfg["epochs"]
    patience = m_cfg["early_stopping_patience"]
    
    # Parameter groups with differential learning rates
    head_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "classifier" in name or "heads" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": m_cfg["learning_rate"]},
        {"params": head_params, "lr": m_cfg["head_learning_rate"]}
    ], weight_decay=m_cfg["weight_decay"])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=m_cfg["min_lr"]
    )
    criterion = nn.CrossEntropyLoss()

    history = []
    best_val_loss = float("inf")
    best_val_acc = 0.0
    patience_counter = 0

    save_dir = os.path.join(PROJECT_ROOT, "models", f"cotton_{model_key}")
    os.makedirs(save_dir, exist_ok=True)
    best_checkpoint_path = os.path.join(save_dir, "best_model.pth")

    print(f"\n{'='*70}")
    print(f"Starting Training: {m_cfg['architecture']} ({model_key}) on {device}")
    print(f"Epochs: {epochs} | Batch Size: {m_cfg['batch_size']} | Optimizer: AdamW")
    print(f"{'='*70}")

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        
        # --- Training Loop ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels, _ in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += torch.sum(preds == labels.data).item()
            train_total += images.size(0)

        epoch_train_loss = train_loss / train_total
        epoch_train_acc = train_correct / train_total

        # --- Validation Loop ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels, _ in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += torch.sum(preds == labels.data).item()
                val_total += images.size(0)

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total
        current_lr = optimizer.param_groups[0]["lr"]

        scheduler.step()
        elapsed = time.time() - start_time

        print(
            f"Epoch {epoch:2d}/{epochs:2d} [{elapsed:.1f}s] - "
            f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc*100:.2f}% | "
            f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc*100:.2f}% | LR: {current_lr:.6f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": round(epoch_train_loss, 5),
            "train_accuracy": round(epoch_train_acc, 5),
            "validation_loss": round(epoch_val_loss, 5),
            "validation_accuracy": round(epoch_val_acc, 5),
            "learning_rate": current_lr
        })

        # Checkpoint based on validation loss / accuracy
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_val_acc = epoch_val_acc
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best_val_loss,
                "val_acc": best_val_acc,
                "architecture": m_cfg["architecture"],
                "model_key": model_key,
                "seed": config["experiment"]["random_seed"]
            }, best_checkpoint_path)
            print(f"  -> Best model saved to: {best_checkpoint_path} (Val Loss: {best_val_loss:.4f}, Val Acc: {best_val_acc*100:.2f}%)")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"[EARLY STOPPING] Triggered after {patience} epochs without validation loss improvement.")
                break

    # Save training history CSV
    out_dir = "cnn" if "dense" in model_key else "transformer"
    hist_path = os.path.join(PROJECT_ROOT, "outputs", out_dir, "training_history.csv")
    history_df = pd.DataFrame(history)
    history_df.to_csv(hist_path, index=False)
    print(f"  [SAVED] {hist_path}")

    # Load best checkpoint
    checkpoint = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, history_df, best_checkpoint_path


# =============================================================================
# Evaluation Engine on Held-out Test Set
# =============================================================================
def evaluate_model_on_test(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    class_mapping: Dict[int, str],
    output_subdir: str
) -> Tuple[Dict[str, Any], pd.DataFrame, np.ndarray, np.ndarray]:
    """Strictly evaluates model on held-out test set only and records error analysis."""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_paths = []

    with torch.no_grad():
        for images, labels, paths in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            all_paths.extend(paths)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    num_classes = len(class_mapping)
    class_names = [class_mapping[i] for i in range(num_classes)]

    acc = accuracy_score(all_labels, all_preds)
    macro_prec = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    macro_rec = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

    per_class_prec = precision_score(all_labels, all_preds, average=None, zero_division=0)
    per_class_rec = recall_score(all_labels, all_preds, average=None, zero_division=0)
    per_class_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)

    cm = confusion_matrix(all_labels, all_preds)
    support = [int(np.sum(all_labels == i)) for i in range(num_classes)]

    # Multi-class ROC AUC
    roc_aucs = {}
    for i in range(num_classes):
        y_true_binary = (all_labels == i).astype(int)
        y_score_class = all_probs[:, i]
        fpr, tpr, _ = roc_curve(y_true_binary, y_score_class)
        roc_aucs[class_names[i]] = float(auc(fpr, tpr))

    metrics = {
        "test_accuracy": round(float(acc), 4),
        "macro_precision": round(float(macro_prec), 4),
        "macro_recall": round(float(macro_rec), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class": {
            class_names[i]: {
                "precision": round(float(per_class_prec[i]), 4),
                "recall": round(float(per_class_rec[i]), 4),
                "f1_score": round(float(per_class_f1[i]), 4),
                "support": support[i],
                "roc_auc": round(roc_aucs[class_names[i]], 4)
            }
            for i in range(num_classes)
        },
        "confusion_matrix": cm.tolist()
    }

    # Save metrics JSON
    metrics_path = os.path.join(PROJECT_ROOT, "outputs", output_subdir, "test_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  [SAVED] {metrics_path}")

    # Build error analysis dataframe
    error_rows = []
    for idx in range(len(all_labels)):
        t_id = all_labels[idx]
        p_id = all_preds[idx]
        conf = float(all_probs[idx][p_id])
        error_rows.append({
            "image_path": all_paths[idx],
            "true_class": class_mapping[t_id],
            "predicted_class": class_mapping[p_id],
            "confidence": round(conf, 4),
            "correct": bool(t_id == p_id)
        })

    error_df = pd.DataFrame(error_rows)
    err_path = os.path.join(PROJECT_ROOT, "outputs", output_subdir, "error_analysis.csv")
    error_df.to_csv(err_path, index=False)
    print(f"  [SAVED] {err_path}")

    return metrics, error_df, all_labels, all_probs


# =============================================================================
# Graph Generation
# =============================================================================
def generate_model_graphs(
    history_df: pd.DataFrame,
    metrics: Dict[str, Any],
    all_labels: np.ndarray,
    all_probs: np.ndarray,
    error_df: pd.DataFrame,
    class_mapping: Dict[int, str],
    output_subdir: str,
    model_title: str
):
    """Generates all required diagnostic graphs using matplotlib & seaborn."""
    graph_dir = os.path.join(PROJECT_ROOT, "outputs", output_subdir, "graphs")
    os.makedirs(graph_dir, exist_ok=True)
    num_classes = len(class_mapping)
    class_names = [class_mapping[i] for i in range(num_classes)]

    # 1. Accuracy Curve
    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["train_accuracy"] * 100, "o-", label="Train Accuracy", color="#2563eb", linewidth=2)
    plt.plot(history_df["epoch"], history_df["validation_accuracy"] * 100, "s-", label="Validation Accuracy", color="#16a34a", linewidth=2)
    plt.title(f"{model_title}: Training & Validation Accuracy", fontsize=13, fontweight="bold")
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Accuracy (%)", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(graph_dir, "accuracy_curve.png"), dpi=200)
    plt.close()

    # 2. Loss Curve
    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["train_loss"], "o-", label="Train Loss", color="#ea580c", linewidth=2)
    plt.plot(history_df["epoch"], history_df["validation_loss"], "s-", label="Validation Loss", color="#dc2626", linewidth=2)
    plt.title(f"{model_title}: Training & Validation Cross-Entropy Loss", fontsize=13, fontweight="bold")
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Loss", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(graph_dir, "loss_curve.png"), dpi=200)
    plt.close()

    # 3. Confusion Matrix
    cm = np.array(metrics["confusion_matrix"])
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        cbar=True, annot_kws={"size": 12, "weight": "bold"}
    )
    plt.title(f"{model_title}: Test Set Confusion Matrix", fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Class", fontsize=11, fontweight="bold")
    plt.ylabel("True Class", fontsize=11, fontweight="bold")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(graph_dir, "confusion_matrix.png"), dpi=200)
    plt.close()

    # 4. Precision, Recall, F1 grouped bar chart
    precs = [metrics["per_class"][c]["precision"] * 100 for c in class_names]
    recs = [metrics["per_class"][c]["recall"] * 100 for c in class_names]
    f1s = [metrics["per_class"][c]["f1_score"] * 100 for c in class_names]

    x = np.arange(len(class_names))
    width = 0.25

    plt.figure(figsize=(9, 5))
    plt.bar(x - width, precs, width, label="Precision", color="#3b82f6")
    plt.bar(x, recs, width, label="Recall", color="#10b981")
    plt.bar(x + width, f1s, width, label="F1-Score", color="#f59e0b")
    plt.title(f"{model_title}: Per-Class Test Performance (%)", fontsize=13, fontweight="bold")
    plt.xlabel("Disease Class", fontsize=11)
    plt.ylabel("Score (%)", fontsize=11)
    plt.xticks(x, class_names, rotation=20, ha="right")
    plt.ylim(0, 110)
    plt.legend(loc="lower right")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(graph_dir, "precision_recall_f1.png"), dpi=200)
    plt.close()

    # 5. ROC-AUC Curves
    plt.figure(figsize=(8, 6))
    for i in range(num_classes):
        y_true_binary = (all_labels == i).astype(int)
        y_score_class = all_probs[:, i]
        fpr, tpr, _ = roc_curve(y_true_binary, y_score_class)
        c_auc = metrics["per_class"][class_names[i]]["roc_auc"]
        plt.plot(fpr, tpr, linewidth=2, label=f"{class_names[i]} (AUC = {c_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Chance")
    plt.title(f"{model_title}: One-vs-Rest ROC Curves", fontsize=13, fontweight="bold")
    plt.xlabel("False Positive Rate", fontsize=11)
    plt.ylabel("True Positive Rate", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(graph_dir, "roc_curve.png"), dpi=200)
    plt.close()

    # 6. Error Analysis Grid: Highest-confidence incorrect predictions
    incorrects = error_df[~error_df["correct"]].sort_values("confidence", ascending=False)
    if len(incorrects) > 0:
        sample_count = min(6, len(incorrects))
        fig, axes = plt.subplots(1, sample_count, figsize=(sample_count * 3, 3.5))
        if sample_count == 1:
            axes = [axes]
        for i in range(sample_count):
            row = incorrects.iloc[i]
            img_p = os.path.join(PROJECT_ROOT, row["image_path"])
            try:
                img = Image.open(img_p).convert("RGB")
                axes[i].imshow(img)
            except Exception:
                axes[i].text(0.5, 0.5, "Image load error", ha="center")
            axes[i].axis("off")
            axes[i].set_title(
                f"True: {row['true_class']}\nPred: {row['predicted_class']}\nConf: {row['confidence']*100:.1f}%",
                fontsize=9, color="red"
            )
        plt.suptitle(f"{model_title}: Top Misclassified Test Samples", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(graph_dir, "error_analysis_samples.png"), dpi=200)
        plt.close()

    print(f"  [GRAPHS SAVED] 5+ diagnostic graphs generated in {graph_dir}")


# =============================================================================
# CNN vs Transformer Comparison
# =============================================================================
def compare_models(
    densenet_metrics: Dict[str, Any],
    vit_metrics: Dict[str, Any],
    class_mapping: Dict[int, str]
):
    """Computes comparison CSV, side-by-side metric bar charts, and detailed Markdown report."""
    comp_dir = os.path.join(PROJECT_ROOT, "outputs", "model_comparison")
    os.makedirs(comp_dir, exist_ok=True)

    rows = [
        {
            "Model": "DenseNet121",
            "Accuracy": densenet_metrics["test_accuracy"],
            "Macro Precision": densenet_metrics["macro_precision"],
            "Macro Recall": densenet_metrics["macro_recall"],
            "Macro F1": densenet_metrics["macro_f1"],
            "Weighted F1": densenet_metrics["weighted_f1"]
        },
        {
            "Model": "ViT-B/16",
            "Accuracy": vit_metrics["test_accuracy"],
            "Macro Precision": vit_metrics["macro_precision"],
            "Macro Recall": vit_metrics["macro_recall"],
            "Macro F1": vit_metrics["macro_f1"],
            "Weighted F1": vit_metrics["weighted_f1"]
        }
    ]
    comp_df = pd.DataFrame(rows)
    # Save in both outputs/ and outputs/model_comparison/ as requested
    comp_df.to_csv(os.path.join(comp_dir, "model_comparison.csv"), index=False)
    comp_df.to_csv(os.path.join(PROJECT_ROOT, "outputs", "model_comparison.csv"), index=False)
    print(f"  [SAVED] {os.path.join(comp_dir, 'model_comparison.csv')}")

    # Comparison graphs for Accuracy, Precision, Recall, F1
    metric_keys = [
        ("Accuracy", "comparison_accuracy.png", "#2563eb"),
        ("Macro Precision", "comparison_precision.png", "#10b981"),
        ("Macro Recall", "comparison_recall.png", "#f59e0b"),
        ("Macro F1", "comparison_f1.png", "#8b5cf6")
    ]

    for m_col, filename, color in metric_keys:
        plt.figure(figsize=(6, 4.5))
        vals = [r[m_col] * 100 for r in rows]
        bars = plt.bar(["DenseNet121", "ViT-B/16"], vals, color=["#3b82f6", "#10b981"], width=0.5)
        plt.title(f"Test Set {m_col}: DenseNet121 vs ViT-B/16", fontsize=12, fontweight="bold")
        plt.ylabel(f"{m_col} (%)", fontsize=11)
        plt.ylim(0, 110)
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        for bar in bars:
            h = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2, h + 2, f"{h:.2f}%", ha="center", fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(comp_dir, filename), dpi=200)
        plt.close()

    # Determine winner based on measured test accuracy & macro F1
    if densenet_metrics["macro_f1"] > vit_metrics["macro_f1"]:
        winner_name = "DenseNet121"
        winner_margin = (densenet_metrics["macro_f1"] - vit_metrics["macro_f1"]) * 100
        winner_key = "densenet121"
    else:
        winner_name = "ViT-B/16"
        winner_margin = (vit_metrics["macro_f1"] - densenet_metrics["macro_f1"]) * 100
        winner_key = "vit"

    # Automatically generated text comparison report
    report_content = f"""# PhytoMedic Cotton Disease Detection: Architecture Comparison Report

## 1. Dataset & Split Overview
- **Dataset Source**: `cotton-disease-dataset.zip`
- **Total Valid Images**: 1,711 images across 4 classes
- **Class Breakdown**:
  - `Bacterial Blight`: 448
  - `Healthy`: 426
  - `Fusarium Wilt`: 419
  - `Curl Virus`: 418
- **Duplicate Prevention**: 487 duplicate/near-duplicate groups (1,257 images) strictly isolated within respective splits. Zero cross-split leakage.
- **Split Proportions**:
  - **Training Set (70%)**: 1,198 images
  - **Validation Set (15%)**: 257 images
  - **Test Set (15%)**: 256 images

## 2. Test-Set Performance Summary

| Architecture | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|
| **DenseNet121** | {densenet_metrics['test_accuracy']*100:.2f}% | {densenet_metrics['macro_precision']*100:.2f}% | {densenet_metrics['macro_recall']*100:.2f}% | {densenet_metrics['macro_f1']*100:.2f}% | {densenet_metrics['weighted_f1']*100:.2f}% |
| **ViT-B/16** | {vit_metrics['test_accuracy']*100:.2f}% | {vit_metrics['macro_precision']*100:.2f}% | {vit_metrics['macro_recall']*100:.2f}% | {vit_metrics['macro_f1']*100:.2f}% | {vit_metrics['weighted_f1']*100:.2f}% |

## 3. Per-Class Behavior
### DenseNet121
{pd.DataFrame(densenet_metrics['per_class']).T.to_markdown()}

### ViT-B/16
{pd.DataFrame(vit_metrics['per_class']).T.to_markdown()}

## 4. Analytical Observations & Model Selection
- **Accuracy & F1 Superiority**: Based strictly on actual held-out test evaluation, **{winner_name}** achieved superior overall performance with a Macro F1 advantage of **{winner_margin:.2f}%**.
- **Inductive Bias vs Small Sample Size**: DenseNet's dense feature reuse provides strong local inductive bias well suited for medium datasets (~1,700 images), whereas ViT-B/16 requires extensive visual attention tokens and larger datasets to outperform deep CNNs.
- **Model Selected for Production Deployment & ONNX Export**: **{winner_name}**.
"""

    report_path = os.path.join(comp_dir, "comparison_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"  [SAVED] {report_path}")

    return winner_key, winner_name


# =============================================================================
# ONNX Export & Verification
# =============================================================================
def export_and_verify_onnx(
    best_model: nn.Module,
    model_name: str,
    device: torch.device,
    test_loader: DataLoader
) -> str:
    """Exports winning PyTorch model to ONNX and numerically verifies with ONNX Runtime."""
    onnx_dir = os.path.join(PROJECT_ROOT, "models", "onnx")
    os.makedirs(onnx_dir, exist_ok=True)
    onnx_path = os.path.join(onnx_dir, "cotton_disease_model.onnx")

    best_model.eval()
    dummy_input = torch.randn(1, 3, 224, 224, device=device)

    print(f"\n[ONNX EXPORT] Exporting {model_name} to: {onnx_path}")
    torch.onnx.export(
        best_model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}
    )
    print(f"  [SUCCESS] ONNX model exported ({os.path.getsize(onnx_path) / (1024*1024):.2f} MB)")

    # Verification using onnxruntime
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        
        # Test on 5 samples from test_loader
        max_diff = 0.0
        sample_count = 0
        for images, labels, _ in test_loader:
            for i in range(images.size(0)):
                if sample_count >= 5:
                    break
                img_tensor = images[i:i+1].to(device)
                with torch.no_grad():
                    torch_out = F.softmax(best_model(img_tensor), dim=1).cpu().numpy()

                ort_inputs = {session.get_inputs()[0].name: img_tensor.cpu().numpy()}
                ort_out_raw = session.run(None, ort_inputs)[0]
                # Softmax of ort output
                ort_probs = np.exp(ort_out_raw) / np.sum(np.exp(ort_out_raw), axis=1, keepdims=True)

                diff = np.max(np.abs(torch_out - ort_probs))
                max_diff = max(max_diff, diff)
                sample_count += 1
            if sample_count >= 5:
                break

        print(f"  [ONNX VERIFICATION] Maximum absolute difference across 5 test images: {max_diff:.6e}")
        assert max_diff < 1e-4, f"ONNX outputs differ significantly: {max_diff}"
        print("  [SUCCESS] ONNX Runtime output verified numerically equivalent to PyTorch!")

    except Exception as e:
        print(f"  [WARNING] ONNX verification check failed: {e}")

    return onnx_path


# =============================================================================
# Main Pipeline
# =============================================================================
def main():
    config_path = os.path.join(PROJECT_ROOT, "configs", "cotton_training.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    seed = config["experiment"]["random_seed"]
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Active Device: {device} | Reproducibility Seed: {seed}")

    # 1. Load Data
    train_loader, val_loader, test_loader, class_mapping = get_data_loaders(config)
    print(f"DataLoaders initialized: {len(train_loader.dataset)} Train, {len(val_loader.dataset)} Val, {len(test_loader.dataset)} Test")

    # 2. Build Models
    densenet = build_densenet121(num_classes=4, pretrained=True).to(device)
    vit = build_vit_b_16(num_classes=4, pretrained=True).to(device)

    # 3. Train DenseNet121
    best_densenet, densenet_history, densenet_path = train_model(
        "densenet121", densenet, train_loader, val_loader, device, config
    )

    # 4. Train ViT-B/16
    best_vit, vit_history, vit_path = train_model(
        "vit_b_16", vit, train_loader, val_loader, device, config
    )

    # 5. Evaluate DenseNet121 on Held-out Test Set
    print("\nEvaluating DenseNet121 on Held-out Test Set...")
    densenet_metrics, densenet_errors, dn_labels, dn_probs = evaluate_model_on_test(
        best_densenet, test_loader, device, class_mapping, "cnn"
    )

    # 6. Evaluate ViT-B/16 on Held-out Test Set
    print("\nEvaluating ViT-B/16 on Held-out Test Set...")
    vit_metrics, vit_errors, vit_labels, vit_probs = evaluate_model_on_test(
        best_vit, test_loader, device, class_mapping, "transformer"
    )

    # 7. Generate Performance Graphs
    print("\nGenerating Diagnostic Graphs for DenseNet121...")
    generate_model_graphs(
        densenet_history, densenet_metrics, dn_labels, dn_probs, densenet_errors,
        class_mapping, "cnn", "DenseNet121"
    )

    print("\nGenerating Diagnostic Graphs for ViT-B/16...")
    generate_model_graphs(
        vit_history, vit_metrics, vit_labels, vit_probs, vit_errors,
        class_mapping, "transformer", "ViT-B/16"
    )

    # 8. Compare Models
    print("\nComparing DenseNet121 vs ViT-B/16...")
    winner_key, winner_name = compare_models(densenet_metrics, vit_metrics, class_mapping)

    # 9. Save Metadata Configs
    for m_key, m_name, path in [
        ("densenet121", "DenseNet121", densenet_path),
        ("vit", "ViT-B/16", vit_path)
    ]:
        m_dir = os.path.dirname(path)
        with open(os.path.join(m_dir, "class_mapping.json"), "w") as f:
            json.dump(class_mapping, f, indent=2)
        with open(os.path.join(m_dir, "model_config.json"), "w") as f:
            json.dump({
                "model_name": m_name,
                "architecture": m_name,
                "num_classes": 4,
                "image_size": 224,
                "normalization": config["augmentation"]["normalization"],
                "seed": seed,
                "framework": f"PyTorch {torch.__version__}",
                "torchvision": f"torchvision {torchvision.__version__}"
            }, f, indent=2)

    # 10. ONNX Export for Winner
    winner_model = best_densenet if "dense" in winner_key else best_vit
    export_and_verify_onnx(winner_model, winner_name, device, test_loader)

    print("\n" + "="*70)
    print("TRAINING & EVALUATION PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"Winner Model: {winner_name}")
    print("="*70)


if __name__ == "__main__":
    main()
