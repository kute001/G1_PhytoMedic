"""
PhytoMedic Sugarcane Dataset Loader Wrapper
===========================================
Provides backward-compatible export from training.sugarcane.dataset.
"""

from training.sugarcane.dataset import (
    SugarcaneDataset,
    verify_dataset_integrity,
    create_stratified_splits,
    get_dataloaders
)

__all__ = [
    "SugarcaneDataset",
    "verify_dataset_integrity",
    "create_stratified_splits",
    "get_dataloaders"
]
