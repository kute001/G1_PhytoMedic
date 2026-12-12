"""
PhytoMedic Sugarcane Gating Validator Training Wrapper
======================================================
Provides backward-compatible export and runner from training.sugarcane.train_validator.
"""

from training.sugarcane.train_validator import (
    GatingDataset,
    train_validator,
    main
)

__all__ = [
    "GatingDataset",
    "train_validator",
    "main"
]

if __name__ == "__main__":
    main()
