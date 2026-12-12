"""
PhytoMedic Sugarcane Evaluation Wrapper
=======================================
Provides backward-compatible export from training.sugarcane.evaluation.evaluate.
"""

from training.sugarcane.evaluation.evaluate import evaluate_model_on_test_set

__all__ = ["evaluate_model_on_test_set"]
