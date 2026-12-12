import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

def calculate_metrics(y_true: List[int], y_pred: List[int], classes: List[str]) -> Dict[str, Any]:
    """
    Computes standard multi-class classification metrics:
    - Overall Accuracy
    - Macro Precision, Weighted Precision
    - Macro Recall, Weighted Recall
    - Macro F1-Score, Weighted F1-Score
    - Classification Report (dict and string)
    """
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    
    acc = accuracy_score(y_true_arr, y_pred_arr)
    
    prec_macro = precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
    prec_weighted = precision_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
    
    rec_macro = recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
    rec_weighted = recall_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
    
    f1_macro = f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)

    report_str = classification_report(
        y_true_arr,
        y_pred_arr,
        target_names=classes,
        digits=4,
        zero_division=0
    )
    report_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    return {
        "accuracy": float(acc),
        "precision_macro": float(prec_macro),
        "precision_weighted": float(prec_weighted),
        "recall_macro": float(rec_macro),
        "recall_weighted": float(rec_weighted),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "classification_report_str": report_str,
        "classification_report_dict": report_dict
    }


def compute_confusion_matrix(y_true: List[int], y_pred: List[int]) -> np.ndarray:
    """
    Computes the raw confusion matrix array.
    """
    return confusion_matrix(y_true, y_pred)


def generate_per_class_summary(y_true: List[int], y_pred: List[int], classes: List[str]) -> pd.DataFrame:
    """
    Generates a structured pandas DataFrame summarizing per-class performance:
    Class Name, Support Count, Correct Count, Precision, Recall, F1-Score, Class Accuracy.
    """
    cm = confusion_matrix(y_true, y_pred)
    per_class_prec = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_class_rec = recall_score(y_true, y_pred, average=None, zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)

    records = []
    for idx, cls_name in enumerate(classes):
        support = int(np.sum(cm[idx, :]))
        correct = int(cm[idx, idx])
        class_acc = float(correct / support) if support > 0 else 0.0
        
        records.append({
            "Class Index": idx,
            "Class Name": cls_name,
            "Support (Total)": support,
            "Correct Predictions": correct,
            "Accuracy": round(class_acc, 4),
            "Precision": round(float(per_class_prec[idx]), 4),
            "Recall": round(float(per_class_rec[idx]), 4),
            "F1-Score": round(float(per_class_f1[idx]), 4)
        })

    return pd.DataFrame(records)
