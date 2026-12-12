"""
PhytoMedic Sugarcane Validator - Binary Gating Model Training Pipeline
======================================================================
Trains the lightweight MobileNetV3-Small binary gating classifier on the
balanced dataset of genuine Sugarcane leaves vs diverse Out-Of-Distribution
(OOD) negative samples (documents, objects, other crops, synthetic textures).

Saves best checkpoint to:
outputs/checkpoints/sugarcane_validator_best.pth
"""

import os
import time
import logging
import pandas as pd
import numpy as np
from PIL import Image
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from config import PhytoMedicConfig
from models.sugarcane_validator import SugarcaneValidatorModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PhytoMedic_Validator_Trainer")


class GatingDataset(Dataset):
    def __init__(self, csv_file: str, transform=None):
        self.df = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = row["filepath"]
        label = float(row["label"])

        try:
            with Image.open(path) as img:
                image = img.convert("RGB")
        except Exception as e:
            logger.error(f"Error loading {path}: {e}")
            raise RuntimeError(f"Corrupted image at {path}")

        if self.transform is not None:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)


def get_transforms(image_size: int = 224):
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])

    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])

    return train_transform, val_transform


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for images, targets in dataloader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(targets)
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        all_preds.extend(probs)
        all_targets.extend(targets.cpu().numpy())

    epoch_loss = total_loss / len(dataloader.dataset)
    binary_preds = (np.array(all_preds) >= 0.5).astype(int)
    acc = accuracy_score(all_targets, binary_preds)

    return epoch_loss, acc


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_probs = []
    all_targets = []

    for images, targets in dataloader:
        images = images.to(device)
        targets = targets.to(device)

        logits = model(images)
        loss = criterion(logits, targets)
        total_loss += loss.item() * len(targets)

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs)
        all_targets.extend(targets.cpu().numpy())

    val_loss = total_loss / len(dataloader.dataset)
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    binary_preds = (all_probs >= 0.5).astype(int)

    acc = accuracy_score(all_targets, binary_preds)
    prec = precision_score(all_targets, binary_preds, zero_division=0)
    rec = recall_score(all_targets, binary_preds, zero_division=0)
    f1 = f1_score(all_targets, binary_preds, zero_division=0)
    auc = roc_auc_score(all_targets, all_probs)

    # Specificity (True Negative Rate)
    tn = np.sum((all_targets == 0) & (binary_preds == 0))
    fp = np.sum((all_targets == 0) & (binary_preds == 1))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "loss": val_loss,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "specificity": specificity,
        "f1": f1,
        "auc": auc
    }


def main():
    config = PhytoMedicConfig()
    device = config.device
    epochs = 6
    batch_size = 32

    logger.info("=" * 70)
    logger.info("Starting Sugarcane Binary Gating Model Training (MobileNetV3-Small)")
    logger.info(f"Target Device: {device.upper()}")
    logger.info("=" * 70)

    splits_dir = os.path.join(config.output_dir, "splits_gating")
    train_csv = os.path.join(splits_dir, "train_gating.csv")
    val_csv = os.path.join(splits_dir, "val_gating.csv")
    test_csv = os.path.join(splits_dir, "test_gating.csv")

    train_tf, val_tf = get_transforms(image_size=config.image_size)

    train_ds = GatingDataset(train_csv, transform=train_tf)
    val_ds = GatingDataset(val_csv, transform=val_tf)
    test_ds = GatingDataset(test_csv, transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    logger.info(f"Datasets: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")

    # Initialize model
    model = SugarcaneValidatorModel(backbone="mobilenet_v3_small", pretrained=True)
    model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_f1 = 0.0
    best_checkpoint_path = os.path.join(config.checkpoint_dir, "sugarcane_validator_best.pth")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        logger.info(
            f"Epoch [{epoch}/{epochs}] ({elapsed:.1f}s) - "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']*100:.2f}%, "
            f"Val Recall: {val_metrics['recall']*100:.2f}%, Val Specificity: {val_metrics['specificity']*100:.2f}%, "
            f"Val AUC: {val_metrics['auc']:.4f}"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_metrics,
                "backbone": "mobilenet_v3_small"
            }, best_checkpoint_path)
            logger.info(f" -> [BEST MODEL SAVED] Val F1: {best_val_f1:.4f} saved to '{best_checkpoint_path}'")

    # Evaluate on holdout test set
    logger.info("=" * 70)
    logger.info("Evaluating Best Validator Model on Test Set...")
    checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, criterion, device)

    logger.info(f"TEST RESULTS for Sugarcane Gating Model:")
    logger.info(f" - Test Accuracy:    {test_metrics['accuracy']*100:.2f}%")
    logger.info(f" - Test Sensitivity: {test_metrics['recall']*100:.2f}% (Sugarcane detection)")
    logger.info(f" - Test Specificity: {test_metrics['specificity']*100:.2f}% (Non-sugarcane rejection)")
    logger.info(f" - Test ROC-AUC:     {test_metrics['auc']:.4f}")
    logger.info(f" - Test F1 Score:    {test_metrics['f1']:.4f}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
