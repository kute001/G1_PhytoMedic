import os
import json
import logging
from typing import Dict, List, Any, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pandas as pd

from config import PhytoMedicConfig
from utils.metrics import calculate_metrics, compute_confusion_matrix, generate_per_class_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PhytoMedic_Eval")


@torch.no_grad()
def evaluate_model_on_test_set(
    model: nn.Module,
    model_name: str,
    test_loader: DataLoader,
    config: PhytoMedicConfig
) -> Tuple[Dict[str, Any], pd.DataFrame, List[Dict[str, Any]]]:
    """
    Evaluates a trained model on the unseen Test Set.
    Returns:
    1. Overall metrics dict (accuracy, macro/weighted precision, recall, f1, classification report)
    2. Per-class summary DataFrame
    3. Detailed sample prediction records for visualizations
    """
    device = config.device
    model = model.to(device)
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    sample_records = []

    logger.info(f"=== Evaluating '{model_name}' on Unseen Test Set ({len(test_loader.dataset)} samples) ===")

    for images, labels, paths in test_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        probs = F.softmax(logits, dim=-1)
        preds = torch.argmax(logits, dim=-1)

        probs_cpu = probs.cpu().numpy()
        preds_cpu = preds.cpu().numpy()
        labels_cpu = labels.cpu().numpy()

        all_preds.extend(preds_cpu.tolist())
        all_labels.extend(labels_cpu.tolist())
        all_probs.extend(probs_cpu.tolist())

        for p, l, pr, prb in zip(paths, labels_cpu, preds_cpu, probs_cpu):
            sample_records.append({
                "image_path": p,
                "true_label": int(l),
                "pred_label": int(pr),
                "true_class": config.classes[l],
                "pred_class": config.classes[pr],
                "confidence": float(prb[pr]),
                "probabilities": {config.classes[i]: float(prb[i]) for i in range(len(config.classes))}
            })

    # Compute global metrics
    metrics = calculate_metrics(all_labels, all_preds, classes=config.classes)
    cm = compute_confusion_matrix(all_labels, all_preds)
    per_class_df = generate_per_class_summary(all_labels, all_preds, classes=config.classes)

    metrics["confusion_matrix"] = cm.tolist()
    metrics["model_name"] = model_name
    metrics["test_samples"] = len(all_labels)

    # Save metrics and per-class reports
    clean_model_name = model_name.lower().replace(" ", "_")
    metrics_json_path = os.path.join(config.metrics_dir, f"{clean_model_name}_test_metrics.json")
    per_class_csv_path = os.path.join(config.metrics_dir, f"{clean_model_name}_per_class_metrics.csv")

    # Serialize JSON (excluding non-serializable objects)
    with open(metrics_json_path, "w") as f:
        json.dump({k: v for k, v in metrics.items() if k != "classification_report_str"}, f, indent=4)

    per_class_df.to_csv(per_class_csv_path, index=False)

    logger.info(f"\n--- Classification Report: {model_name} ---\n{metrics['classification_report_str']}")
    logger.info(f"\n--- Per-Class Summary: {model_name} ---\n{per_class_df.to_string(index=False)}")
    logger.info(f"Test Accuracy: {metrics['accuracy']:.4f} | Test Macro F1: {metrics['f1_macro']:.4f}")

    return metrics, per_class_df, sample_records
