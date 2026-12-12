import os
import time
import logging
from typing import Dict, List, Any, Tuple, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import PhytoMedicConfig
from utils.metrics import calculate_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PhytoMedic_Train")


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
    grad_clip: float = 1.0
) -> Tuple[float, float]:
    """
    Executes a single training epoch across all training batches.
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc="Training", leave=False)
    for images, labels, _ in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(logits, dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{correct/total:.4f}"})

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: str,
    classes: List[str]
) -> Tuple[float, float, float, Dict[str, Any]]:
    """
    Evaluates the model on validation or test dataset.
    Returns: epoch_loss, accuracy, macro_f1, full_metrics_dict
    """
    model.eval()
    running_loss = 0.0
    total = 0
    all_preds = []
    all_labels = []

    for images, labels, _ in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(logits, dim=-1)

        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
        total += labels.size(0)

    epoch_loss = running_loss / total
    metrics = calculate_metrics(all_labels, all_preds, classes=classes)
    epoch_acc = metrics["accuracy"]
    epoch_f1 = metrics["f1_macro"]

    return epoch_loss, epoch_acc, epoch_f1, metrics


def train_model(
    model: nn.Module,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: PhytoMedicConfig,
    epochs: Optional[int] = None
) -> Tuple[nn.Module, Dict[str, List[float]], str]:
    """
    Full training pipeline with AdamW, learning rate scheduler, gradient clipping,
    validation evaluation, early stopping, and automatic checkpointing of best weights.
    """
    num_epochs = epochs or config.epochs
    device = config.device
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=1e-6
    )

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    checkpoint_filename = f"{model_name.lower().replace(' ', '_')}_best.pth"
    best_checkpoint_path = os.path.join(config.checkpoint_dir, checkpoint_filename)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": []
    }

    logger.info(f"=== Starting Training for '{model_name}' on {device.upper()} ===")
    logger.info(f"Epochs: {num_epochs} | LR: {config.learning_rate} | Weight Decay: {config.weight_decay} | Batch: {config.batch_size}")

    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            grad_clip=config.grad_clip_max_norm
        )

        val_loss, val_acc, val_f1, _ = evaluate_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            classes=config.classes
        )

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        logger.info(
            f"Epoch [{epoch:02d}/{num_epochs:02d}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val Macro F1: {val_f1:.4f} | LR: {current_lr:.2e}"
        )

        # Check for model improvement based on validation Macro F1
        if val_f1 > best_val_f1 or (val_f1 == best_val_f1 and val_loss < best_val_loss):
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

            checkpoint_data = {
                "model_name": model_name,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_f1": best_val_f1,
                "best_val_loss": best_val_loss,
                "classes": config.classes,
                "num_classes": config.num_classes
            }
            torch.save(checkpoint_data, best_checkpoint_path)
            logger.info(f"--> Saved new best checkpoint (Val F1: {val_f1:.4f}) to {best_checkpoint_path}")
        else:
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                logger.info(f"Early stopping triggered at epoch {epoch} (No improvement for {config.early_stopping_patience} epochs).")
                break

    total_time = time.time() - start_time
    logger.info(f"Training completed in {total_time/60:.2f} mins. Best Model at Epoch {best_epoch} with Val Macro F1: {best_val_f1:.4f}")

    # Reload best model weights
    if os.path.exists(best_checkpoint_path):
        checkpoint = torch.load(best_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(f"Restored best weights from epoch {best_epoch}.")

    return model, history, best_checkpoint_path
