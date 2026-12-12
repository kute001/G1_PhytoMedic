import os
import torch
from dataclasses import dataclass, field
from typing import List, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def _resolve_data_dir() -> str:
    # 1. Check datasets/sugarcane (new organized structure)
    primary = os.path.join(PROJECT_ROOT, "datasets", "sugarcane")
    if os.path.exists(os.path.join(primary, "Healthy")):
        return primary
    raw = os.path.join(primary, "raw")
    if os.path.exists(os.path.join(raw, "Healthy")):
        return raw
    # 2. Legacy fallback
    legacy = os.path.join(
        PROJECT_ROOT,
        "Sugarcane Leaf Disease Dataset",
        "Sugarcane Leaf Disease Dataset"
    )
    if os.path.exists(legacy):
        return legacy
    return primary

@dataclass
class PhytoMedicConfig:
    # --- Experiment & Project Info ---
    project_name: str = "PhytoMedic"
    module_name: str = "Sugarcane_Leaf_Disease_Classification"
    random_seed: int = 42

    # --- Dataset & Paths ---
    project_root: str = PROJECT_ROOT
    data_dir: str = field(default_factory=_resolve_data_dir)
    output_dir: str = os.path.join(PROJECT_ROOT, "outputs")
    checkpoint_dir: str = os.path.join(output_dir, "checkpoints")
    figure_dir: str = os.path.join(output_dir, "figures")
    metrics_dir: str = os.path.join(output_dir, "metrics")
    splits_dir: str = os.path.join(output_dir, "splits")

    # --- Classes ---
    classes: List[str] = field(default_factory=lambda: ["Healthy", "Mosaic", "RedRot", "Rust", "Yellow"])
    num_classes: int = 5

    # --- Data Splitting Ratios ---
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # --- Image & DataLoader Specs ---
    image_size: int = 224
    image_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    image_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    batch_size: int = 32
    num_workers: int = 0  # 0 for Windows multiprocessing stability

    # --- Model Hyperparameters (Option A: Lightweight CNN + Transformer) ---
    cnn_backbone: str = "densenet121"
    cnn_feature_dim: int = 1024
    cnn_token_dim: int = 64
    d_model: int = 64
    nhead: int = 2
    num_transformer_layers: int = 2
    dim_feedforward: int = 128
    transformer_dropout: float = 0.1
    transformer_activation: str = "gelu"
    cls_proj_dim: int = 128
    fused_feature_dim: int = 1152  # 1024 + 128
    classifier_dropout: float = 0.2

    # --- Training Specs ---
    epochs: int = 30
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    early_stopping_patience: int = 7
    grad_clip_max_norm: float = 1.0

    # --- Hardware Device ---
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.figure_dir, exist_ok=True)
        os.makedirs(self.metrics_dir, exist_ok=True)
        os.makedirs(self.splits_dir, exist_ok=True)
