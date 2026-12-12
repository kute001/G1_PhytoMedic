import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from typing import List, Dict, Any, Optional

# Use a clean, modern aesthetic
plt.rcParams.update({
    "font.sans-serif": "DejaVu Sans",
    "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.8,
    "grid.color": "#ebebeb",
    "grid.linestyle": "--"
})


def plot_class_distribution(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    classes: List[str],
    save_path: str
):
    """
    Plots a grouped bar chart displaying class sample counts across Train, Val, and Test splits.
    """
    train_counts = train_df["class_name"].value_counts().reindex(classes, fill_value=0)
    val_counts = val_df["class_name"].value_counts().reindex(classes, fill_value=0)
    test_counts = test_df["class_name"].value_counts().reindex(classes, fill_value=0)

    plot_df = pd.DataFrame({
        "Class": classes,
        "Train (70%)": [train_counts[c] for c in classes],
        "Validation (15%)": [val_counts[c] for c in classes],
        "Test (15%)": [test_counts[c] for c in classes]
    })

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    x = np.arange(len(classes))
    width = 0.26

    rects1 = ax.bar(x - width, plot_df["Train (70%)"], width, label=f"Train ({len(train_df)})", color="#2b5c8f")
    rects2 = ax.bar(x, plot_df["Validation (15%)"], width, label=f"Validation ({len(val_df)})", color="#3498db")
    rects3 = ax.bar(x + width, plot_df["Test (15%)"], width, label=f"Test ({len(test_df)})", color="#2ecc71")

    ax.set_ylabel("Number of Leaf Images", fontsize=12, fontweight="bold")
    ax.set_title("Sugarcane Leaf Disease Dataset - Stratified Class Distribution", fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=11, fontweight="semibold")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=11)
    ax.grid(axis="y", alpha=0.7)

    # Add count labels on bars
    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height}",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def plot_training_curves(
    history: Dict[str, List[float]],
    model_name: str,
    save_path: str
):
    """
    Plots dual-panel training curves:
    Left: Training Loss vs. Validation Loss
    Right: Training Accuracy vs. Validation Accuracy
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # Loss Curve
    ax1.plot(epochs, history["train_loss"], label="Train Loss", color="#e74c3c", linewidth=2.2, marker="o", markersize=4)
    ax1.plot(epochs, history["val_loss"], label="Val Loss", color="#2980b9", linewidth=2.2, linestyle="--", marker="s", markersize=4)
    ax1.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=11, fontweight="bold")
    ax1.set_title(f"{model_name} - Loss Trajectory", fontsize=12, fontweight="bold")
    ax1.grid(True, alpha=0.6)
    ax1.legend(frameon=True, facecolor="white", fontsize=10)

    # Accuracy Curve
    ax2.plot(epochs, history["train_acc"], label="Train Accuracy", color="#27ae60", linewidth=2.2, marker="o", markersize=4)
    ax2.plot(epochs, history["val_acc"], label="Val Accuracy", color="#8e44ad", linewidth=2.2, linestyle="--", marker="s", markersize=4)
    ax2.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Accuracy", fontsize=11, fontweight="bold")
    ax2.set_title(f"{model_name} - Accuracy Trajectory", fontsize=12, fontweight="bold")
    ax2.grid(True, alpha=0.6)
    ax2.legend(frameon=True, facecolor="white", fontsize=10)

    plt.suptitle(f"Training and Validation Dynamics: {model_name}", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: List[str],
    model_name: str,
    save_path: str,
    normalize: bool = True
):
    """
    Plots a rich Seaborn heatmap confusion matrix.
    Includes both raw sample counts and normalized percentage annotations.
    """
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)

    annot_matrix = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot_matrix[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.1%})"

    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=300)
    sns.heatmap(
        cm_norm if normalize else cm,
        annot=annot_matrix,
        fmt="",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=True,
        square=True,
        linewidths=1,
        linecolor="#ffffff",
        ax=ax,
        annot_kws={"size": 10, "weight": "bold"}
    )

    ax.set_xlabel("Predicted Class", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_ylabel("Ground Truth Class", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_title(f"Confusion Matrix: {model_name} (Test Set)", fontsize=14, fontweight="bold", pad=15)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def plot_sample_predictions(
    sample_records: List[Dict[str, Any]],
    classes: List[str],
    model_name: str,
    save_path: str,
    max_samples: int = 16
):
    """
    Visualizes a grid of test leaf images with true label, predicted label, and confidence score.
    Green border/title indicates correct classification, red indicates misclassification.
    """
    samples_to_plot = sample_records[:max_samples]
    num_samples = len(samples_to_plot)
    if num_samples == 0:
        return

    cols = 4
    rows = int(np.ceil(num_samples / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows), dpi=300)
    axes = np.array(axes).reshape(-1)

    for i in range(len(axes)):
        if i < num_samples:
            sample = samples_to_plot[i]
            img_path = sample["image_path"]
            true_cls = sample["true_class"]
            pred_cls = sample["pred_class"]
            conf = sample["confidence"]
            is_correct = (true_cls == pred_cls)

            try:
                img = Image.open(img_path).convert("RGB")
                axes[i].imshow(img)
            except Exception:
                axes[i].text(0.5, 0.5, "Image Load Error", ha="center", va="center")

            title_color = "#27ae60" if is_correct else "#c0392b"
            title_text = f"True: {true_cls}\nPred: {pred_cls} ({conf:.1%})"
            axes[i].set_title(title_text, fontsize=10, fontweight="bold", color=title_color, pad=8)
            axes[i].axis("off")
            for spine in axes[i].spines.values():
                spine.set_edgecolor(title_color)
                spine.set_linewidth(2)
        else:
            axes[i].axis("off")

    plt.suptitle(f"Sample Predictions with Confidence ({model_name} on Test Set)", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_model_comparison(
    baseline_metrics: Dict[str, float],
    hybrid_metrics: Dict[str, float],
    save_path: str
):
    """
    Bar chart comparing Key Performance Indicators between DenseNet121 Baseline and Option A Hybrid Model.
    """
    metric_keys = ["accuracy", "f1_macro", "precision_macro", "recall_macro"]
    metric_names = ["Accuracy", "Macro F1", "Macro Precision", "Macro Recall"]

    base_vals = [baseline_metrics.get(k, 0.0) * 100 for k in metric_keys]
    hyb_vals = [hybrid_metrics.get(k, 0.0) * 100 for k in metric_keys]

    x = np.arange(len(metric_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
    rects1 = ax.bar(x - width/2, base_vals, width, label="DenseNet121 Baseline", color="#34495e")
    rects2 = ax.bar(x + width/2, hyb_vals, width, label="Option A Hybrid (CNN + Transformer)", color="#2980b9")

    ax.set_ylabel("Score (%)", fontsize=12, fontweight="bold")
    ax.set_title("Empirical Test Set Performance Comparison", fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=11, fontweight="semibold")
    ax.set_ylim(0, 105)
    ax.legend(frameon=True, facecolor="white", fontsize=11, loc="lower right")
    ax.grid(axis="y", alpha=0.7)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.2f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=9, fontweight="bold")

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
