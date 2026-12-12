import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict, Any

class SugarcaneHybridModel(nn.Module):
    """
    Option A: Lightweight CNN + Transformer Hybrid Architecture for Sugarcane Disease Detection.
    
    Dataflow & Tensor Dimensions:
    1. Input: [B, 3, 224, 224]
    2. DenseNet121 Feature Extractor + Global Avg Pool: [B, 1024] (f_cnn)
    3. Project CNN feature to 64-d token: [B, 1, 64] (t_cnn)
    4. Learnable Class Token: [B, 1, 64] (t_cls)
    5. Sequence Assembly: Concat([t_cls, t_cnn], dim=1) -> Exactly 2 tokens: [B, 2, 64]
    6. Learnable Positional Encoding: Added to [B, 2, 64]
    7. Lightweight Transformer Encoder (2 layers, 2 heads, d_ff=128, GELU): [B, 2, 64]
    8. Extract Class Token Representation (index 0): [B, 64] (h_cls)
    9. Project Class Token Representation: [B, 128] (h_trans)
    10. Feature Concatenation: Concat([f_cnn, h_trans], dim=1) -> [B, 1152]
    11. Classification Head: [B, 1152] -> [B, num_classes] (logits)
    """
    def __init__(
        self,
        num_classes: int = 5,
        pretrained: bool = True,
        cnn_feature_dim: int = 1024,
        cnn_token_dim: int = 64,
        d_model: int = 64,
        nhead: int = 2,
        num_transformer_layers: int = 2,
        dim_feedforward: int = 128,
        transformer_dropout: float = 0.1,
        transformer_activation: str = "gelu",
        cls_proj_dim: int = 128,
        classifier_dropout: float = 0.2
    ):
        super().__init__()
        
        self.cnn_feature_dim = cnn_feature_dim
        self.cnn_token_dim = cnn_token_dim
        self.d_model = d_model
        self.cls_proj_dim = cls_proj_dim
        self.fused_dim = cnn_feature_dim + cls_proj_dim  # 1024 + 128 = 1152
        
        # 1. Pretrained DenseNet121 Backbone
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        densenet = models.densenet121(weights=weights)
        self.backbone_features = densenet.features
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 2. Linear projection: 1024-d CNN feature -> 64-d CNN token
        self.cnn_to_token = nn.Sequential(
            nn.Linear(cnn_feature_dim, cnn_token_dim),
            nn.LayerNorm(cnn_token_dim)
        )

        # 3. Learnable 64-d Class Token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        
        # 4. Learnable Positional Embeddings for exactly 2 tokens
        self.pos_embedding = nn.Parameter(torch.zeros(1, 2, d_model))
        self.pos_dropout = nn.Dropout(p=transformer_dropout)

        # 5. Lightweight Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=transformer_dropout,
            activation=F.gelu if transformer_activation.lower() == "gelu" else transformer_activation,
            batch_first=True,
            norm_first=False
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_transformer_layers
        )

        # 6. Class Token Representation Projection: 64-d -> 128-d
        self.cls_projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, cls_proj_dim),
            nn.GELU()
        )

        # 7. Classification Head: 1152-d -> num_classes
        self.classifier = nn.Sequential(
            nn.Dropout(p=classifier_dropout),
            nn.Linear(self.fused_dim, num_classes)
        )

        # Weight initialization for Transformer & projection components
        self._init_weights()

    def _init_weights(self):
        # Truncated normal initialization for CLS token and pos embeddings
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        
        for m in [self.cnn_to_token, self.cls_projection, self.classifier]:
            for layer in m.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def extract_cnn_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts 1024-d global average pooled CNN features.
        [B, 3, 224, 224] -> [B, 1024]
        """
        feats = self.backbone_features(x)
        out = F.relu(feats, inplace=True)
        out = self.global_pool(out)
        f_cnn = torch.flatten(out, 1)  # [B, 1024]
        return f_cnn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of Option A Hybrid Architecture.
        Input: [B, 3, 224, 224]
        Output: [B, num_classes] (logits)
        """
        B = x.shape[0]

        # Stage 1: CNN Feature Extraction -> [B, 1024]
        f_cnn = self.extract_cnn_features(x)

        # Stage 2: Project to 64-d CNN-derived token -> [B, 1, 64]
        t_cnn = self.cnn_to_token(f_cnn).unsqueeze(1)

        # Stage 3: Expand learnable Class Token across batch -> [B, 1, 64]
        t_cls = self.cls_token.expand(B, -1, -1)

        # Stage 4: Concatenate into exactly 2 tokens sequence: [t_cls, t_cnn] -> [B, 2, 64]
        tokens = torch.cat([t_cls, t_cnn], dim=1)

        # Stage 5: Add Positional Embeddings -> [B, 2, 64]
        tokens = self.pos_dropout(tokens + self.pos_embedding)

        # Stage 6: Pass through Lightweight Transformer Encoder -> [B, 2, 64]
        transformer_out = self.transformer_encoder(tokens)

        # Stage 7: Extract updated Class Token representation (token at index 0) -> [B, 64]
        h_cls = transformer_out[:, 0, :]

        # Stage 8: Project Class Token representation: 64 -> 128 -> [B, 128]
        h_trans = self.cls_projection(h_cls)

        # Stage 9: Concatenate original 1024-d CNN feature and 128-d Transformer feature -> [B, 1152]
        f_fused = torch.cat([f_cnn, h_trans], dim=1)

        # Stage 10: Final Disease Classifier -> [B, num_classes]
        logits = self.classifier(f_fused)

        return logits

    def forward_detailed(self, x: torch.Tensor) -> Dict[str, Any]:
        """
        Debug/Diagnostic forward pass returning intermediate tensor dimensions.
        """
        B = x.shape[0]
        f_cnn = self.extract_cnn_features(x)
        t_cnn = self.cnn_to_token(f_cnn).unsqueeze(1)
        t_cls = self.cls_token.expand(B, -1, -1)
        tokens_in = t_cls_and_cnn = torch.cat([t_cls, t_cnn], dim=1)
        tokens_pos = self.pos_dropout(tokens_in + self.pos_embedding)
        transformer_out = self.transformer_encoder(tokens_pos)
        h_cls = transformer_out[:, 0, :]
        h_trans = self.cls_projection(h_cls)
        f_fused = torch.cat([f_cnn, h_trans], dim=1)
        logits = self.classifier(f_fused)

        return {
            "input_shape": list(x.shape),
            "f_cnn_shape": list(f_cnn.shape),
            "t_cnn_shape": list(t_cnn.shape),
            "t_cls_shape": list(t_cls.shape),
            "tokens_sequence_shape": list(tokens_in.shape),
            "transformer_out_shape": list(transformer_out.shape),
            "h_cls_shape": list(h_cls.shape),
            "h_trans_shape": list(h_trans.shape),
            "f_fused_shape": list(f_fused.shape),
            "logits_shape": list(logits.shape)
        }
