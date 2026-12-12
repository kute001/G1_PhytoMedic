"""
PhytoMedic Gating Dataset Generator Wrapper
===========================================
Provides backward-compatible export and runner from training.sugarcane.prepare_gating.
"""

from training.sugarcane.prepare_gating import (
    get_all_sugarcane_images,
    generate_synthetic_document_image,
    generate_texture_noise_image,
    main
)

__all__ = [
    "get_all_sugarcane_images",
    "generate_synthetic_document_image",
    "generate_texture_noise_image",
    "main"
]

if __name__ == "__main__":
    main()
