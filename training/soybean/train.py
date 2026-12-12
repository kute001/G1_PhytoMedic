"""
PhytoMedic Soybean Disease Classification: DenseNet121 vs ViT-B/16 Pipeline
===========================================================================
End-to-end reproducible training, AMP mixed-precision acceleration, logging,
comprehensive test evaluation, visualization, and model comparison.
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
    classification_report
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import yaml

# Ensure UTF-8 output
sys.stdout.reconfigure(encoding='utf-8')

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


class SoybeanDataset(Dataset):
    """PyTorch Dataset loading soybean images from metadata CSV."""
    def __init__(self, csv_path: str, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["file_path"]
        class_id = int(row["class_id"])

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        return image, class_id, img_path


def get_data_loaders(config: dict) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[int, str]]:
    ds_cfg = config["dataset"]
    aug_cfg = config["augmentation"]

    norm_mean = aug_cfg["normalization"]["mean"]
    norm_std = aug_cfg["normalization"]["std"]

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

    val_test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(ds_cfg["image_size"]),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm_mean, std=norm_std)
    ])

    train_csv = os.path.join(PROJECT_ROOT, ds_cfg["train_csv"])
    val_csv = os.path.join(PROJECT_ROOT, ds_cfg["val_csv"])
    test_csv = os.path.join(PROJECT_ROOT, ds_cfg["test_csv"])
    mapping_path = os.path.join(PROJECT_ROOT, ds_cfg["class_mapping"])

    with open(mapping_path, "r", encoding="utf-8") as f:
        class_mapping = {int(k): v for k, v in json.load(f).items()}

    train_dataset = SoybeanDataset(train_csv, transform=train_transform)
    val_dataset = SoybeanDataset(val_csv, transform=val_test_transform)
    test_dataset = SoybeanDataset(test_csv, transform=val_test_transform)

    batch_size = config["current_model"]["batch_size"]
    num_workers = 0  # 0 is safest on Windows to prevent multiprocessing issues

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())

    return train_loader, val_loader, test_loader, class_mapping


def build_model(arch: str, num_classes: int = 6) -> nn.Module:
    arch_lower = arch.lower()
    if "vit" in arch_lower or "transformer" in arch_lower:
        print("  Initializing Vision Transformer: ViT-B/16 (ImageNet-1K pretrained)...")
        weights = models.ViT_B_16_Weights.DEFAULT
        model = models.vit_b_16(weights=weights)
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)
        # Initialize head with normal distribution
        nn.init.xavier_uniform_(model.heads.head.weight)
        nn.init.zeros_(model.heads.head.bias)
    else:
        print("  Initializing Convolutional Network: DenseNet121 (ImageNet-1K pretrained)...")
        weights = models.DenseNet121_Weights.DEFAULT
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
        nn.init.xavier_uniform_(model.classifier.weight)
        nn.init.zeros_(model.classifier.bias)

    return model


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    grad_accum_steps: int = 1,
    use_amp: bool = True
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    optimizer.zero_grad()
    for batch_idx, (images, targets, _) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if use_amp and device.type == "cuda":
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, targets)
                loss_scaled = loss / grad_accum_steps
            scaler.scale(loss_scaled).backward()

            if (batch_idx + 1) % grad_accum_steps == 0 or (batch_idx + 1) == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss_scaled = loss / grad_accum_steps
            loss_scaled.backward()

            if (batch_idx + 1) % grad_accum_steps == 0 or (batch_idx + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == targets).sum().item()
        total += images.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, targets, _ in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == targets).sum().item()
            total += images.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def evaluate_test_set(
    model: nn.Module,
    loader: DataLoader,
    class_mapping: Dict[int, str],
    device: torch.device
) -> Dict[str, Any]:
    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for images, targets, _ in loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            probs = F.softmax(outputs, dim=-1)

            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)

    num_classes = len(class_mapping)
    class_names = [class_mapping[i] for i in range(num_classes)]

    acc = float(accuracy_score(all_targets, all_preds))
    macro_p = float(precision_score(all_targets, all_preds, average="macro", zero_division=0))
    macro_r = float(recall_score(all_targets, all_preds, average="macro", zero_division=0))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(all_targets, all_preds, average="weighted", zero_division=0))

    per_class_p = precision_score(all_targets, all_preds, average=None, zero_division=0)
    per_class_r = recall_score(all_targets, all_preds, average=None, zero_division=0)
    per_class_f1 = f1_score(all_targets, all_preds, average=None, zero_division=0)

    cm = confusion_matrix(all_targets, all_preds, labels=list(range(num_classes)))

    per_class_metrics = {}
    for i in range(num_classes):
        per_class_metrics[class_names[i]] = {
            "class_id": i,
            "precision": float(per_class_p[i]),
            "recall": float(per_class_r[i]),
            "f1_score": float(per_class_f1[i]),
            "support": int((all_targets == i).sum())
        }

    return {
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "all_preds": all_preds.tolist(),
        "all_targets": all_targets.tolist(),
        "class_names": class_names
    }


def generate_graphs(
    history_df: pd.DataFrame,
    test_metrics: Dict[str, Any],
    graphs_dir: str,
    model_name: str
):
    os.makedirs(graphs_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.1)

    # 1. Training & Validation Accuracy vs Epoch
    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["train_accuracy"] * 100, label="Train Accuracy", marker="o", color="#10B981", lw=2.5)
    plt.plot(history_df["epoch"], history_df["validation_accuracy"] * 100, label="Validation Accuracy", marker="s", color="#3B82F6", lw=2.5)
    plt.title(f"{model_name} — Accuracy vs Epoch", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Accuracy (%)", fontsize=12)
    plt.ylim(0, 105)
    plt.legend(frameon=True, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(graphs_dir, "accuracy_vs_epoch.png"), dpi=200)
    plt.close()

    # 2. Training & Validation Loss vs Epoch
    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["train_loss"], label="Train Loss", marker="o", color="#EF4444", lw=2.5)
    plt.plot(history_df["epoch"], history_df["validation_loss"], label="Validation Loss", marker="s", color="#F59E0B", lw=2.5)
    plt.title(f"{model_name} — Loss vs Epoch", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Cross-Entropy Loss", fontsize=12)
    plt.legend(frameon=True, loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(graphs_dir, "loss_vs_epoch.png"), dpi=200)
    plt.close()

    # 3. Confusion Matrix
    cm = np.array(test_metrics["confusion_matrix"])
    class_names = test_metrics["class_names"]
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, cbar=True)
    plt.title(f"{model_name} — Confusion Matrix (Test Set)", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(graphs_dir, "confusion_matrix.png"), dpi=200)
    plt.close()

    # 4. Per-Class Precision, Recall, F1 Bar Chart
    per_class = test_metrics["per_class"]
    c_labels = list(per_class.keys())
    precisions = [per_class[c]["precision"] * 100 for c in c_labels]
    recalls = [per_class[c]["recall"] * 100 for c in c_labels]
    f1s = [per_class[c]["f1_score"] * 100 for c in c_labels]

    x = np.arange(len(c_labels))
    width = 0.26

    plt.figure(figsize=(10, 6))
    plt.bar(x - width, precisions, width, label="Precision", color="#3B82F6")
    plt.bar(x, recalls, width, label="Recall", color="#10B981")
    plt.bar(x + width, f1s, width, label="F1-Score", color="#8B5CF6")
    plt.title(f"{model_name} — Per-Class Performance Metrics", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Soybean Class", fontsize=12)
    plt.ylabel("Score (%)", fontsize=12)
    plt.ylim(0, 110)
    plt.xticks(x, c_labels, rotation=30, ha="right")
    plt.legend(frameon=True, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(graphs_dir, "per_class_prf1.png"), dpi=200)
    plt.close()

    print(f"  [GRAPHS] Saved 4 evaluation graphs to {graphs_dir}")


def run_pipeline():
    config_path = os.path.join(PROJECT_ROOT, "configs", "soybean_training.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    set_seed(config["experiment"]["random_seed"])

    # Determine device
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print(f"Using GPU device: {torch.cuda.get_device_name(0)} (VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB)")
    else:
        device = torch.device("cpu")
        print("Using CPU device.")

    model_configs = [
        ("densenet121", config["models"]["densenet121"]),
        ("vit_b_16", config["models"]["vit_b_16"])
    ]

    all_test_results = {}

    for model_key, m_cfg in model_configs:
        config["current_model"] = m_cfg
        arch_name = m_cfg["architecture"]
        print("\n" + "=" * 70)
        print(f"TRAINING MODEL: {arch_name} ({model_key})")
        print("=" * 70)

        train_loader, val_loader, test_loader, class_mapping = get_data_loaders(config)
        print(f"Data batches: Train={len(train_loader)} ({len(train_loader.dataset)} imgs), "
              f"Val={len(val_loader)} ({len(val_loader.dataset)} imgs), "
              f"Test={len(test_loader)} ({len(test_loader.dataset)} imgs)")

        model = build_model(arch_name, num_classes=config["dataset"]["num_classes"]).to(device)

        # Differential learning rates for backbone vs classifier head
        head_params = []
        backbone_params = []
        for name, param in model.named_parameters():
            if "classifier" in name or "head" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)

        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": m_cfg["learning_rate"]},
            {"params": head_params, "lr": m_cfg["head_learning_rate"]}
        ], weight_decay=m_cfg["weight_decay"])

        epochs = m_cfg["epochs"]
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=m_cfg["min_lr"])
        criterion = nn.CrossEntropyLoss()
        scaler = torch.cuda.amp.GradScaler(enabled=(m_cfg.get("use_amp", True) and device.type == "cuda"))

        # Setup output directories
        output_subfolder = "densenet121" if "dense" in model_key else "vit"
        model_save_dir = os.path.join(PROJECT_ROOT, "models", "soybean", output_subfolder)
        outputs_dir = os.path.join(PROJECT_ROOT, "outputs", "soybean", output_subfolder)
        graphs_dir = os.path.join(outputs_dir, "graphs")
        os.makedirs(model_save_dir, exist_ok=True)
        os.makedirs(outputs_dir, exist_ok=True)
        os.makedirs(graphs_dir, exist_ok=True)

        best_val_acc = 0.0
        best_checkpoint_path = os.path.join(model_save_dir, "best_model.pth")
        history = []
        patience = m_cfg["early_stopping_patience"]
        epochs_no_improve = 0

        start_time = time.time()

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_loss, train_acc = train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                grad_accum_steps=m_cfg.get("gradient_accumulation_steps", 1),
                use_amp=m_cfg.get("use_amp", True)
            )
            val_loss, val_acc = validate(model, val_loader, criterion, device)
            scheduler.step()
            cur_lr = scheduler.get_last_lr()[0]
            elapsed = time.time() - t0

            print(f"  Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:.1f}s) — "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | LR: {cur_lr:.6f}")

            history.append({
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "train_accuracy": round(train_acc, 5),
                "validation_loss": round(val_loss, 5),
                "validation_accuracy": round(val_acc, 5),
                "learning_rate": round(cur_lr, 7)
            })

            # Save best checkpoint
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                epochs_no_improve = 0
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                    "architecture": arch_name,
                    "num_classes": config["dataset"]["num_classes"],
                    "class_mapping": class_mapping
                }, best_checkpoint_path)
                print(f"    --> [SAVED BEST MODEL] Val Acc: {val_acc*100:.2f}% to {best_checkpoint_path}")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"  Early stopping triggered after {epoch} epochs.")
                    break

        total_train_time = time.time() - start_time
        print(f"Total training time for {arch_name}: {total_train_time:.1f}s")

        # Save training_history.csv
        history_df = pd.DataFrame(history)
        history_csv_path = os.path.join(outputs_dir, "training_history.csv")
        history_df.to_csv(history_csv_path, index=False)
        print(f"Saved training history to: {history_csv_path}")

        # Load best checkpoint for test evaluation
        print(f"\nEvaluating Best {arch_name} on untouched Test Set...")
        best_ckpt = torch.load(best_checkpoint_path, map_location=device)
        model.load_state_dict(best_ckpt["model_state_dict"])

        test_metrics = evaluate_test_set(model, test_loader, class_mapping, device)
        all_test_results[model_key] = test_metrics

        # Save test_metrics.json
        test_metrics_json_path = os.path.join(outputs_dir, "test_metrics.json")
        with open(test_metrics_json_path, "w", encoding="utf-8") as f:
            json.dump({
                "model": arch_name,
                "best_val_acc": best_val_acc,
                "test_accuracy": test_metrics["accuracy"],
                "macro_precision": test_metrics["macro_precision"],
                "macro_recall": test_metrics["macro_recall"],
                "macro_f1": test_metrics["macro_f1"],
                "weighted_f1": test_metrics["weighted_f1"],
                "per_class": test_metrics["per_class"],
                "confusion_matrix": test_metrics["confusion_matrix"]
            }, f, indent=4)
        print(f"Saved test metrics to: {test_metrics_json_path}")
        print(f"  Test Accuracy: {test_metrics['accuracy']*100:.2f}% | "
              f"Macro F1: {test_metrics['macro_f1']*100:.2f}% | "
              f"Weighted F1: {test_metrics['weighted_f1']*100:.2f}%")

        # Generate actual performance graphs
        generate_graphs(history_df, test_metrics, graphs_dir, arch_name)

    # =========================================================================
    # STEP 14: MODEL COMPARISON
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 14: MODEL COMPARISON — DenseNet121 vs ViT-B/16")
    print("=" * 70)

    comparison_data = []
    for m_key, metrics in all_test_results.items():
        name = "DenseNet121" if "dense" in m_key else "ViT-B/16"
        comparison_data.append({
            "model": name,
            "accuracy": round(metrics["accuracy"] * 100, 2),
            "macro_precision": round(metrics["macro_precision"] * 100, 2),
            "macro_recall": round(metrics["macro_recall"] * 100, 2),
            "macro_f1": round(metrics["macro_f1"] * 100, 2),
            "weighted_f1": round(metrics["weighted_f1"] * 100, 2)
        })

    comp_df = pd.DataFrame(comparison_data)
    comp_csv_path = os.path.join(PROJECT_ROOT, "outputs", "soybean", "model_comparison.csv")
    comp_df.to_csv(comp_csv_path, index=False)
    print("\nModel Comparison Table:")
    print(comp_df.to_string(index=False))
    print(f"\nSaved model comparison to: {comp_csv_path}")

    # Generate Comparison Bar Chart
    plt.figure(figsize=(9, 6))
    metrics_to_plot = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    x = np.arange(len(metrics_to_plot))
    width = 0.35

    m1_scores = [comp_df[comp_df["model"] == "DenseNet121"][m].values[0] for m in metrics_to_plot]
    m2_scores = [comp_df[comp_df["model"] == "ViT-B/16"][m].values[0] for m in metrics_to_plot]

    plt.bar(x - width/2, m1_scores, width, label="DenseNet121", color="#3B82F6")
    plt.bar(x + width/2, m2_scores, width, label="ViT-B/16", color="#10B981")

    for i in range(len(metrics_to_plot)):
        plt.text(x[i] - width/2, m1_scores[i] + 1, f"{m1_scores[i]:.1f}%", ha="center", fontsize=10, fontweight="bold")
        plt.text(x[i] + width/2, m2_scores[i] + 1, f"{m2_scores[i]:.1f}%", ha="center", fontsize=10, fontweight="bold")

    plt.title("Model Comparison — DenseNet121 vs ViT-B/16 (Test Set)", fontsize=14, fontweight="bold", pad=12)
    plt.ylabel("Score (%)", fontsize=12)
    plt.ylim(0, 115)
    plt.xticks(x, ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"], fontsize=11)
    plt.legend(frameon=True, loc="lower right")
    plt.tight_layout()
    comparison_img_path = os.path.join(PROJECT_ROOT, "outputs", "soybean", "model_comparison.png")
    plt.savefig(comparison_img_path, dpi=200)
    plt.close()
    print(f"Saved comparison graph to: {comparison_img_path}")

    # Determine Winner
    winner = comp_df.sort_values(by="macro_f1", ascending=False).iloc[0]["model"]
    print(f"\n[WINNER DETERMINED]: {winner} achieved highest Macro F1 score on the test set!")


if __name__ == "__main__":
    run_pipeline()
