"""
PhytoMedic Multi-Crop Training Framework
========================================
Separates crop-specific model architectures, dataset preparation,
and training pipelines:
- training.cotton: Cotton disease classification pipeline (DenseNet121 & ViT-B/16)
- training.soybean: Soybean disease classification pipeline (DenseNet121 & ViT-B/16)
- training.sugarcane: Sugarcane disease classification & gating pipeline (DenseNet121 + Transformer & MobileNetV3)
"""
