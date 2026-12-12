"""
PhytoMedic Sugarcane Leaf Validator Engine
==========================================
Provides deep learning binary gating filter using MobileNetV3-Small to verify
sugarcane leaf domain membership with confidence >= 0.85.
"""

import os
import logging
from typing import Union, Tuple, Dict, Any, Optional
from PIL import Image

import torch
from torchvision import transforms

from app.models.sugarcane_validator import SugarcaneValidatorModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PhytoMedic_Validator")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

DEFAULT_VALIDATOR_CHECKPOINTS = [
    os.path.join(PROJECT_ROOT, "models", "sugarcane", "sugarcane_validator_best.pth"),
    os.path.join(PROJECT_ROOT, "outputs", "checkpoints", "sugarcane_validator_best.pth"),
    os.path.join(PROJECT_ROOT, "outputs", "sugarcane", "checkpoints", "sugarcane_validator_best.pth"),
]


class SugarcaneValidator:
    """
    Inference service for the binary Sugarcane domain gating validator.
    Determines if an image belongs to the target Sugarcane distribution or Out-of-Distribution (OOD).
    """
    GATE_THRESHOLD = 0.85  # Strict domain validation threshold

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        gate_threshold: float = 0.85
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.gate_threshold = gate_threshold

        resolved_checkpoint = None
        if checkpoint_path and os.path.exists(checkpoint_path):
            resolved_checkpoint = checkpoint_path
        else:
            for p in DEFAULT_VALIDATOR_CHECKPOINTS:
                if os.path.exists(p):
                    resolved_checkpoint = p
                    break

        if not resolved_checkpoint:
            raise FileNotFoundError(
                f"Validator checkpoint not found in any standard path: {DEFAULT_VALIDATOR_CHECKPOINTS}"
            )

        logger.info(f"Loading Sugarcane Validator model from: {resolved_checkpoint}")
        self.model = SugarcaneValidatorModel(backbone="mobilenet_v3_small", pretrained=False)
        
        try:
            checkpoint = torch.load(resolved_checkpoint, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(resolved_checkpoint, map_location=self.device)
        state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    @torch.no_grad()
    def verify(self, image: Union[str, Image.Image]) -> Dict[str, Any]:
        """
        Evaluates whether an image contains a sugarcane leaf.
        """
        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"Image not found at path: {image}")
            pil_img = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        else:
            raise ValueError(f"Unsupported image input type: {type(image)}")

        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        logit = self.model(tensor)
        prob = torch.sigmoid(logit).item()

        is_sugarcane = (prob >= self.gate_threshold)

        return {
            "is_sugarcane": bool(is_sugarcane),
            "confidence": float(prob),
            "gate_threshold": float(self.gate_threshold),
            "verdict": "ACCEPTED" if is_sugarcane else "REJECTED_OUT_OF_DOMAIN"
        }
