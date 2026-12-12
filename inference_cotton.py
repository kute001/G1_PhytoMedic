"""
PhytoMedic Cotton Inference CLI Entrypoint
==========================================
Provides backward-compatible CLI inference for cotton leaf disease detection.
"""

import os
import sys
import argparse
import json

from app.inference.cotton_predictor import CottonPredictor

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

def main():
    parser = argparse.ArgumentParser(description="PhytoMedic Cotton Disease Predictor CLI")
    parser.add_argument("--image", type=str, required=True, help="Path to input cotton image")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to PyTorch checkpoint (.pth)")
    parser.add_argument("--onnx", type=str, default=None, help="Path to ONNX model (.onnx)")
    parser.add_argument("--mapping", type=str, default=None, help="Path to class_mapping.json")
    parser.add_argument("--arch", type=str, default="DenseNet121", choices=["DenseNet121", "ViT-B/16"])
    args = parser.parse_args()

    # Default model resolution
    chk = args.checkpoint
    if not chk and not args.onnx:
        default_chk = os.path.join(PROJECT_ROOT, "models", "cotton", "densenet121", "best_model.pth")
        if not os.path.exists(default_chk):
            default_chk = os.path.join(PROJECT_ROOT, "models", "cotton_densenet121", "best_model.pth")
        chk = default_chk

    mapping = args.mapping
    if not mapping:
        default_map = os.path.join(PROJECT_ROOT, "datasets", "cotton", "metadata", "class_mapping.json")
        if not os.path.exists(default_map):
            default_map = os.path.join(PROJECT_ROOT, "datasets", "metadata", "class_mapping.json")
        mapping = default_map

    predictor = CottonPredictor(
        checkpoint_path=chk,
        onnx_path=args.onnx,
        class_mapping_path=mapping,
        architecture=args.arch
    )

    result = predictor.predict(args.image)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
