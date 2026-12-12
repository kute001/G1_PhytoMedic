import os
import argparse
import json
import logging
from typing import Dict, List, Any, Union, Optional
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision import transforms

from app.config.sugarcane_config import PhytoMedicConfig
from app.models.densenet_baseline import DenseNetBaseline
from app.models.hybrid_model import SugarcaneHybridModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PhytoMedic_Inference")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

DEFAULT_HYBRID_CHECKPOINTS = [
    os.path.join(PROJECT_ROOT, "models", "sugarcane", "option_a_hybrid_model_best.pth"),
    os.path.join(PROJECT_ROOT, "outputs", "checkpoints", "option_a_hybrid_model_best.pth"),
    os.path.join(PROJECT_ROOT, "outputs", "sugarcane", "checkpoints", "option_a_hybrid_model_best.pth"),
]


class PhytoMedicPredictor:
    """
    Inference engine for PhytoMedic Sugarcane Disease Detection.
    Supports single image and batch inference.
    """
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        model_type: str = "hybrid",
        device: Optional[str] = None
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.config = PhytoMedicConfig()
        self.classes = self.config.classes
        
        resolved_checkpoint = None
        if checkpoint_path and os.path.exists(checkpoint_path):
            resolved_checkpoint = checkpoint_path
        else:
            for p in DEFAULT_HYBRID_CHECKPOINTS:
                if os.path.exists(p):
                    resolved_checkpoint = p
                    break

        if not resolved_checkpoint:
            raise FileNotFoundError(f"Checkpoint file not found in: {DEFAULT_HYBRID_CHECKPOINTS}")

        logger.info(f"Loading checkpoint from: {resolved_checkpoint}")
        try:
            checkpoint = torch.load(resolved_checkpoint, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(resolved_checkpoint, map_location=self.device)

        # Initialize model
        if model_type.lower() == "baseline" or "densenet_baseline" in resolved_checkpoint.lower():
            self.model = DenseNetBaseline(num_classes=self.config.num_classes, pretrained=False)
            self.model_name = "DenseNet121 Baseline"
        else:
            self.model = SugarcaneHybridModel(
                num_classes=self.config.num_classes,
                pretrained=False,
                cnn_feature_dim=self.config.cnn_feature_dim,
                cnn_token_dim=self.config.cnn_token_dim,
                d_model=self.config.d_model,
                nhead=self.config.nhead,
                num_transformer_layers=self.config.num_transformer_layers,
                dim_feedforward=self.config.dim_feedforward,
                transformer_dropout=self.config.transformer_dropout,
                cls_proj_dim=self.config.cls_proj_dim
            )
            self.model_name = "Option A Hybrid Model"

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((self.config.image_size, self.config.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.config.image_mean, std=self.config.image_std)
        ])

    def preprocess(self, image_input: Union[str, Image.Image]) -> torch.Tensor:
        if isinstance(image_input, str):
            image = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            image = image_input.convert("RGB")
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")
        
        return self.transform(image).unsqueeze(0)

    @torch.no_grad()
    def predict(self, image_input: Union[str, Image.Image]) -> Dict[str, Any]:
        """
        Runs single image inference.
        """
        tensor = self.preprocess(image_input).to(self.device)
        logits = self.model(tensor)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        pred_idx = int(probs.argmax())
        pred_class = self.classes[pred_idx]
        confidence = float(probs[pred_idx])

        class_probabilities = {
            self.classes[i]: float(probs[i]) for i in range(len(self.classes))
        }

        return {
            "predicted_class": pred_class,
            "predicted_index": pred_idx,
            "confidence": confidence,
            "class_probabilities": class_probabilities,
            "model_used": self.model_name
        }

    @torch.no_grad()
    def predict_batch(self, image_paths: List[str]) -> List[Dict[str, Any]]:
        results = []
        for path in image_paths:
            try:
                res = self.predict(path)
                res["image_path"] = path
                results.append(res)
            except Exception as e:
                logger.error(f"Error predicting image {path}: {e}")
                results.append({"image_path": path, "error": str(e)})
        return results
