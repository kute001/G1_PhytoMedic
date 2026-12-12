"""
PhytoMedic Sugarcane Leaf Validator - Binary Gating Model Architecture
======================================================================
This module defines a lightweight binary classification network designed to
verify whether an uploaded image contains a genuine Sugarcane leaf before
passing it downstream to the specialized 5-class disease classifier.

Architecture:
- Backbone: MobileNetV3-Small (or ResNet18) pretrained on ImageNet-1K.
- Head: Feature extraction -> Adaptive AvgPool -> Linear projection -> Sigmoid output.
- Target Output: P(is_sugarcane) in [0.0, 1.0].
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import MobileNet_V3_Small_Weights, ResNet18_Weights


class SugarcaneValidatorModel(nn.Module):
    """
    Lightweight neural binary classifier for Sugarcane leaf domain verification.
    """
    def __init__(self, backbone: str = "mobilenet_v3_small", pretrained: bool = True):
        super(SugarcaneValidatorModel, self).__init__()
        self.backbone_name = backbone.lower()

        if self.backbone_name == "resnet18":
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            base_model = models.resnet18(weights=weights)
            in_features = base_model.fc.in_features
            base_model.fc = nn.Identity()
            self.feature_extractor = base_model
            self.classifier = nn.Sequential(
                nn.Linear(in_features, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(64, 1)
            )
        else:
            # Default: MobileNetV3-Small (< 10MB, ultra-fast CPU forward pass)
            weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            base_model = models.mobilenet_v3_small(weights=weights)
            in_features = base_model.classifier[0].in_features
            base_model.classifier = nn.Identity()
            self.feature_extractor = base_model
            self.classifier = nn.Sequential(
                nn.Linear(in_features, 128),
                nn.Hardswish(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(128, 1)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning unnormalized logit for BCEWithLogitsLoss.
        """
        features = self.feature_extractor(x)
        logits = self.classifier(features)
        return logits.squeeze(-1)

    def predict_probability(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass applying Sigmoid activation to return probability in [0, 1].
        """
        logits = self.forward(x)
        return torch.sigmoid(logits)


if __name__ == "__main__":
    model = SugarcaneValidatorModel(backbone="mobilenet_v3_small", pretrained=False)
    dummy_input = torch.randn(2, 3, 224, 224)
    out_logits = model(dummy_input)
    out_probs = model.predict_probability(dummy_input)
    print(f"Validator Model initialized successfully.")
    print(f"Logits shape: {out_logits.shape}, Probs shape: {out_probs.shape}")
    print(f"Sample probs: {out_probs}")
