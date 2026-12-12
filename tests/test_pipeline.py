import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import unittest
import torch
import numpy as np
import pandas as pd

from config import PhytoMedicConfig
from models.densenet_baseline import DenseNetBaseline
from models.hybrid_model import SugarcaneHybridModel
from utils.metrics import calculate_metrics, compute_confusion_matrix, generate_per_class_summary
from dataset import create_stratified_splits

class TestPhytoMedicPipeline(unittest.TestCase):
    def setUp(self):
        self.config = PhytoMedicConfig()
        self.classes = self.config.classes
        self.batch_size = 4
        self.dummy_images = torch.randn(self.batch_size, 3, 224, 224)

    def test_densenet_baseline_shapes(self):
        """Test Baseline DenseNet121 tensor dimensions"""
        model = DenseNetBaseline(num_classes=self.config.num_classes, pretrained=False)
        features = model.extract_features(self.dummy_images)
        self.assertEqual(features.shape, (self.batch_size, 1024), "CNN features must be [B, 1024]")
        
        logits = model(self.dummy_images)
        self.assertEqual(logits.shape, (self.batch_size, 5), "Logits must be [B, 5]")

    def test_hybrid_model_shapes(self):
        """Test Option A Hybrid Architecture tensor dimensions at every stage"""
        model = SugarcaneHybridModel(
            num_classes=self.config.num_classes,
            pretrained=False,
            cnn_feature_dim=1024,
            cnn_token_dim=64,
            d_model=64,
            nhead=2,
            num_transformer_layers=2,
            dim_feedforward=128,
            transformer_dropout=0.1,
            cls_proj_dim=128
        )
        
        details = model.forward_detailed(self.dummy_images)
        
        # Verify exact tensor shapes as specified in requirements
        self.assertEqual(details["f_cnn_shape"], [self.batch_size, 1024], "f_cnn must be [B, 1024]")
        self.assertEqual(details["t_cnn_shape"], [self.batch_size, 1, 64], "t_cnn must be [B, 1, 64]")
        self.assertEqual(details["t_cls_shape"], [self.batch_size, 1, 64], "t_cls must be [B, 1, 64]")
        self.assertEqual(details["tokens_sequence_shape"], [self.batch_size, 2, 64], "Tokens sequence must be exactly [B, 2, 64]")
        self.assertEqual(details["transformer_out_shape"], [self.batch_size, 2, 64], "Transformer output must be [B, 2, 64]")
        self.assertEqual(details["h_cls_shape"], [self.batch_size, 64], "Class token representation must be [B, 64]")
        self.assertEqual(details["h_trans_shape"], [self.batch_size, 128], "Projected class representation must be [B, 128]")
        self.assertEqual(details["f_fused_shape"], [self.batch_size, 1152], "Fused representation must be [B, 1152] (1024 + 128)")
        self.assertEqual(details["logits_shape"], [self.batch_size, 5], "Final logits must be [B, 5]")

    def test_stratified_splitting_isolation(self):
        """Test dataset splitting proportions and complete set disjointness (no data leakage)"""
        dummy_paths = [f"path/img_{i}.jpg" for i in range(100)]
        dummy_labels = [self.classes[i % 5] for i in range(100)]
        
        train_df, val_df, test_df = create_stratified_splits(
            image_paths=dummy_paths,
            labels=dummy_labels,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            random_seed=42
        )
        
        # Verify split sizes
        self.assertEqual(len(train_df), 70)
        self.assertEqual(len(val_df), 15)
        self.assertEqual(len(test_df), 15)
        
        # Verify absolute disjointness (no data leakage)
        train_set = set(train_df["image_path"])
        val_set = set(val_df["image_path"])
        test_set = set(test_df["image_path"])
        
        self.assertEqual(len(train_set.intersection(val_set)), 0, "Train and Val must be disjoint")
        self.assertEqual(len(train_set.intersection(test_set)), 0, "Train and Test must be disjoint")
        self.assertEqual(len(val_set.intersection(test_set)), 0, "Val and Test must be disjoint")

    def test_metrics_calculation(self):
        """Test metrics computation"""
        y_true = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
        y_pred = [0, 1, 2, 3, 4, 0, 1, 2, 3, 0]  # 9 correct, 1 wrong (last sample)
        
        metrics = calculate_metrics(y_true, y_pred, self.classes)
        self.assertEqual(metrics["accuracy"], 0.9)
        self.assertTrue("f1_macro" in metrics)
        self.assertTrue("precision_macro" in metrics)
        self.assertTrue("recall_macro" in metrics)
        
        per_class_df = generate_per_class_summary(y_true, y_pred, self.classes)
        self.assertEqual(len(per_class_df), 5)


if __name__ == "__main__":
    unittest.main()
