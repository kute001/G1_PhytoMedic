"""
PhytoMedic Soybean Disease Predictor Engine
===========================================
Supports both PyTorch (.pth) and ONNX (.onnx) runtime inference for soybean leaf diseases:
0 = Healthy
1 = Rust
2 = Mosaic Virus
3 = Septoria Brown Spot
4 = Frogeye Leaf Spot
5 = Caterpillar/Semilooper Pest Attack
"""

import os
import json
import logging
from typing import Dict, Any, Union, Optional
from PIL import Image

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

logger = logging.getLogger("SoybeanPredictor")

DEFAULT_CLASSES = {
    0: "Healthy",
    1: "Rust",
    2: "Mosaic Virus",
    3: "Septoria Brown Spot",
    4: "Frogeye Leaf Spot",
    5: "Caterpillar/Semilooper Pest Attack"
}


class SoybeanPredictor:
    """Inference engine for Soybean leaf disease detection."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        onnx_path: Optional[str] = None,
        class_mapping_path: Optional[str] = None,
        architecture: str = "DenseNet121",
        device: Optional[str] = None
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.architecture = architecture
        self.use_onnx = False
        self.session = None

        # Load class mappings
        if class_mapping_path and os.path.exists(class_mapping_path):
            with open(class_mapping_path, "r", encoding="utf-8") as f:
                self.classes = {int(k): v for k, v in json.load(f).items()}
        else:
            self.classes = DEFAULT_CLASSES

        # Preprocessing transforms (ImageNet standard matching training/val)
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Attempt ONNX initialization if requested and available
        if onnx_path and os.path.exists(onnx_path):
            try:
                import onnxruntime as ort
                self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
                self.input_name = self.session.get_inputs()[0].name
                self.use_onnx = True
                logger.info(f"Loaded Soybean ONNX model from: {onnx_path}")
                return
            except Exception as e:
                logger.warning(f"Could not load ONNX model ({e}), falling back to PyTorch checkpoint.")

        # PyTorch Checkpoint Loading
        if checkpoint_path and os.path.exists(checkpoint_path):
            logger.info(f"Loading Soybean PyTorch model ({architecture}) from: {checkpoint_path}")
            try:
                checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            except TypeError:
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            # Detect architecture from checkpoint if saved or argument
            arch_lower = checkpoint.get("architecture", architecture).lower()
            if "vit" in arch_lower or "transformer" in arch_lower:
                import torchvision.models as models
                self.model = models.vit_b_16(weights=None)
                self.model.heads.head = torch.nn.Linear(self.model.heads.head.in_features, len(self.classes))
            else:
                import torchvision.models as models
                self.model = models.densenet121(weights=None)
                self.model.classifier = torch.nn.Linear(self.model.classifier.in_features, len(self.classes))

            state_dict = checkpoint.get("model_state_dict", checkpoint)
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"Soybean PyTorch model loaded successfully on {self.device.upper()}.")
        else:
            raise FileNotFoundError(f"Neither valid checkpoint nor ONNX model found at: {checkpoint_path} / {onnx_path}")

    def predict(self, image_input: Union[str, Image.Image]) -> Dict[str, Any]:
        """
        Runs disease classification on a single soybean leaf image.
        Returns:
            dict with crop, predicted_class, confidence, class_probabilities
        """
        if isinstance(image_input, str):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image not found at '{image_input}'.")
            image = Image.open(image_input).convert("RGB")
        else:
            image = image_input.convert("RGB")

        tensor = self.transform(image).unsqueeze(0)

        if self.use_onnx:
            ort_inputs = {self.input_name: tensor.numpy()}
            raw_logits = self.session.run(None, ort_inputs)[0][0]
            exp_logits = np.exp(raw_logits - np.max(raw_logits))
            probs = exp_logits / np.sum(exp_logits)
        else:
            with torch.no_grad():
                logits = self.model(tensor.to(self.device))
                probs = F.softmax(logits, dim=-1).cpu().numpy()[0]

        pred_idx = int(np.argmax(probs))
        pred_class = self.classes[pred_idx]
        confidence = float(probs[pred_idx])

        class_probs = {
            self.classes[i]: round(float(probs[i]), 4)
            for i in range(len(self.classes))
        }

        return {
            "crop": "Soybean",
            "status": "success",
            "predicted_class": pred_class,
            "predicted_index": pred_idx,
            "confidence": round(confidence, 4),
            "class_probabilities": class_probs
        }
