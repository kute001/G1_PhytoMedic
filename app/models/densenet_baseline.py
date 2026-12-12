import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class DenseNetBaseline(nn.Module):
    """
    DenseNet121 Baseline Model for Sugarcane Disease Classification.
    Extracts 1024-dimensional feature representation followed by linear classification.
    """
    def __init__(self, num_classes: int = 5, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        densenet = models.densenet121(weights=weights)
        
        self.features = densenet.features
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(1024, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts global average pooled 1024-dimensional feature representation.
        Input: [B, 3, 224, 224] -> Output: [B, 1024]
        """
        feats = self.features(x)
        out = F.relu(feats, inplace=True)
        out = self.global_pool(out)
        out = torch.flatten(out, 1)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Input: [B, 3, 224, 224] -> Output: [B, num_classes] (logits)
        """
        f_cnn = self.extract_features(x)  # [B, 1024]
        out = self.dropout(f_cnn)
        logits = self.classifier(out)     # [B, num_classes]
        return logits
