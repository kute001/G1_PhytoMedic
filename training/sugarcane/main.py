import os
import sys
import time
import argparse
import logging
import pandas as pd
import torch

from config import PhytoMedicConfig
from dataset import (
    verify_dataset_integrity,
    create_stratified_splits,
    get_dataloaders
)
from models.densenet_baseline import DenseNetBaseline
from models.hybrid_model import SugarcaneHybridModel
from train import train_model
from evaluate import evaluate_model_on_test_set
from utils.plots import (
    plot_class_distribution,
    plot_training_curves,
    plot_confusion_matrix,
    plot_sample_predictions,
    plot_model_comparison
)
from inference import PhytoMedicPredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PhytoMedic_Main")


def parse_args():
    parser = argparse.ArgumentParser(description="PhytoMedic Sugarcane Leaf Disease Detection System")
    parser.add_argument("--data_dir", type=str, default=None, help="Path to sugarcane disease dataset folder")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs per model")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for DataLoader")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for AdamW")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--skip_baseline", action="store_true", help="Skip training DenseNet121 baseline")
    return parser.parse_args()


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import numpy as np
    np.random.seed(seed)
    import random
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    args = parse_args()
    config = PhytoMedicConfig()

    # Apply CLI overrides
    if args.data_dir:
        config.data_dir = args.data_dir
    config.epochs = args.epochs
    config.batch_size = args.batch_size
    config.learning_rate = args.lr
    config.random_seed = args.seed

    set_seed(config.random_seed)

    logger.info("=" * 70)
    logger.info("   🌿 PhytoMedic: Sugarcane Leaf Disease Classification Pipeline")
    logger.info("=" * 70)
    logger.info(f"Using Device: {config.device.upper()}")
    logger.info(f"Dataset Path: {config.data_dir}")
    logger.info(f"Target Classes ({config.num_classes}): {', '.join(config.classes)}")

    # ---------------------------------------------------------
    # 1. Dataset Integrity Verification
    # ---------------------------------------------------------
    logger.info("\n>>> STAGE 1: Verifying Dataset Readability & Integrity...")
    image_paths, labels, corrupted = verify_dataset_integrity(config.data_dir, config.classes)
    
    if len(corrupted) > 0:
        logger.warning(f"Detected {len(corrupted)} corrupted images! Details logged.")
    else:
        logger.info("All images verified without corruption.")

    if len(image_paths) == 0:
        logger.error("No valid images found. Exiting.")
        sys.exit(1)

    # ---------------------------------------------------------
    # 2. Stratified 70 / 15 / 15 Splitting
    # ---------------------------------------------------------
    logger.info("\n>>> STAGE 2: Creating Stratified Splits (70% Train, 15% Val, 15% Test, Seed=42)...")
    train_df, val_df, test_df = create_stratified_splits(
        image_paths=image_paths,
        labels=labels,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        random_seed=config.random_seed,
        save_dir=config.splits_dir
    )

    # Plot & save class distribution
    dist_plot_path = os.path.join(config.figure_dir, "class_distribution.png")
    plot_class_distribution(train_df, val_df, test_df, config.classes, dist_plot_path)
    logger.info(f"Class distribution chart saved to '{dist_plot_path}'.")

    # ---------------------------------------------------------
    # 3. Construct DataLoaders
    # ---------------------------------------------------------
    train_loader, val_loader, test_loader = get_dataloaders(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        image_size=config.image_size,
        mean=config.image_mean,
        std=config.image_std
    )

    baseline_test_metrics = {}
    hybrid_test_metrics = {}

    # ---------------------------------------------------------
    # 4. DenseNet121 Baseline Model
    # ---------------------------------------------------------
    if not args.skip_baseline:
        logger.info("\n" + "=" * 70)
        logger.info("   MODEL 1: Pretrained DenseNet121 Baseline")
        logger.info("=" * 70)
        baseline_model = DenseNetBaseline(
            num_classes=config.num_classes,
            pretrained=True,
            dropout=config.classifier_dropout
        )

        trained_baseline, baseline_history, baseline_ckpt = train_model(
            model=baseline_model,
            model_name="DenseNet121 Baseline",
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            epochs=config.epochs
        )

        # Plot training curves
        base_curve_path = os.path.join(config.figure_dir, "training_curves_baseline.png")
        plot_training_curves(baseline_history, "DenseNet121 Baseline", base_curve_path)

        # Strictly Unseen Test Set Evaluation
        baseline_test_metrics, base_per_class, base_samples = evaluate_model_on_test_set(
            model=trained_baseline,
            model_name="DenseNet121 Baseline",
            test_loader=test_loader,
            config=config
        )

        # Plot confusion matrix and sample predictions
        base_cm_path = os.path.join(config.figure_dir, "confusion_matrix_baseline.png")
        plot_confusion_matrix(
            cm=np.array(baseline_test_metrics["confusion_matrix"]),
            classes=config.classes,
            model_name="DenseNet121 Baseline",
            save_path=base_cm_path
        )
        plot_sample_predictions(
            sample_records=base_samples,
            classes=config.classes,
            model_name="DenseNet121 Baseline",
            save_path=os.path.join(config.figure_dir, "sample_predictions_baseline.png")
        )

    # ---------------------------------------------------------
    # 5. Option A: CNN + Transformer Hybrid Model
    # ---------------------------------------------------------
    logger.info("\n" + "=" * 70)
    logger.info("   MODEL 2: Option A Lightweight CNN + Transformer Hybrid Model")
    logger.info("=" * 70)
    
    hybrid_model = SugarcaneHybridModel(
        num_classes=config.num_classes,
        pretrained=True,
        cnn_feature_dim=config.cnn_feature_dim,
        cnn_token_dim=config.cnn_token_dim,
        d_model=config.d_model,
        nhead=config.nhead,
        num_transformer_layers=config.num_transformer_layers,
        dim_feedforward=config.dim_feedforward,
        transformer_dropout=config.transformer_dropout,
        transformer_activation=config.transformer_activation,
        cls_proj_dim=config.cls_proj_dim,
        classifier_dropout=config.classifier_dropout
    )

    # Verify tensor shapes with a dummy forward pass
    dummy_input = torch.randn(2, 3, config.image_size, config.image_size)
    shapes_info = hybrid_model.forward_detailed(dummy_input)
    logger.info("Verified Hybrid Model Architecture Tensor Shapes:")
    for k, v in shapes_info.items():
        logger.info(f"  - {k}: {v}")

    trained_hybrid, hybrid_history, hybrid_ckpt = train_model(
        model=hybrid_model,
        model_name="Option A Hybrid Model",
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        epochs=config.epochs
    )

    # Plot training curves
    hyb_curve_path = os.path.join(config.figure_dir, "training_curves_hybrid.png")
    plot_training_curves(hybrid_history, "Option A Hybrid Model", hyb_curve_path)

    # Strictly Unseen Test Set Evaluation
    hybrid_test_metrics, hyb_per_class, hyb_samples = evaluate_model_on_test_set(
        model=trained_hybrid,
        model_name="Option A Hybrid Model",
        test_loader=test_loader,
        config=config
    )

    # Plot confusion matrix and sample predictions
    hyb_cm_path = os.path.join(config.figure_dir, "confusion_matrix_hybrid.png")
    plot_confusion_matrix(
        cm=np.array(hybrid_test_metrics["confusion_matrix"]),
        classes=config.classes,
        model_name="Option A Hybrid Model",
        save_path=hyb_cm_path
    )
    plot_sample_predictions(
        sample_records=hyb_samples,
        classes=config.classes,
        model_name="Option A Hybrid Model",
        save_path=os.path.join(config.figure_dir, "sample_predictions_hybrid.png")
    )

    # ---------------------------------------------------------
    # 6. Model Comparison & Summary
    # ---------------------------------------------------------
    if not args.skip_baseline:
        comp_plot_path = os.path.join(config.figure_dir, "model_comparison_bar.png")
        plot_model_comparison(baseline_test_metrics, hybrid_test_metrics, comp_plot_path)

        comp_df = pd.DataFrame([
            {
                "Model": "DenseNet121 Baseline",
                "Accuracy (%)": f"{baseline_test_metrics['accuracy']*100:.2f}%",
                "Macro F1 (%)": f"{baseline_test_metrics['f1_macro']*100:.2f}%",
                "Macro Precision (%)": f"{baseline_test_metrics['precision_macro']*100:.2f}%",
                "Macro Recall (%)": f"{baseline_test_metrics['recall_macro']*100:.2f}%",
                "Weighted F1 (%)": f"{baseline_test_metrics['f1_weighted']*100:.2f}%"
            },
            {
                "Model": "Option A Hybrid (CNN + Transformer)",
                "Accuracy (%)": f"{hybrid_test_metrics['accuracy']*100:.2f}%",
                "Macro F1 (%)": f"{hybrid_test_metrics['f1_macro']*100:.2f}%",
                "Macro Precision (%)": f"{hybrid_test_metrics['precision_macro']*100:.2f}%",
                "Macro Recall (%)": f"{hybrid_test_metrics['recall_macro']*100:.2f}%",
                "Weighted F1 (%)": f"{hybrid_test_metrics['f1_weighted']*100:.2f}%"
            }
        ])
        comp_csv_path = os.path.join(config.metrics_dir, "model_comparison_summary.csv")
        comp_df.to_csv(comp_csv_path, index=False)

        logger.info("\n" + "=" * 70)
        logger.info("   🏆 FINAL EMPIRICAL BENCHMARK COMPARISON (TEST SET)")
        logger.info("=" * 70)
        logger.info(f"\n{comp_df.to_string(index=False)}")

    # ---------------------------------------------------------
    # 7. Sample Inference Demonstration
    # ---------------------------------------------------------
    logger.info("\n>>> STAGE 7: Running Single-Image Inference Demonstration...")
    sample_img_path = test_df.iloc[0]["image_path"]
    predictor = PhytoMedicPredictor(checkpoint_path=hybrid_ckpt, model_type="hybrid")
    pred_res = predictor.predict(sample_img_path)
    logger.info(f"Sample Image: {sample_img_path}")
    logger.info(f"Ground Truth: {test_df.iloc[0]['class_name']}")
    logger.info(f"Predicted Class: {pred_res['predicted_class']} (Confidence: {pred_res['confidence']:.2%})")
    logger.info(f"Probabilities: {pred_res['class_probabilities']}")
    logger.info("\n✅ PhytoMedic Sugarcane Classification Pipeline Completed Successfully!")


if __name__ == "__main__":
    import numpy as np
    main()
