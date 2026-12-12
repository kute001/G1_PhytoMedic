"""
PhytoMedic Sugarcane Predictor Engine Wrapper
=============================================
Provides backward-compatible export of PhytoMedicPredictor from app.inference.sugarcane_predictor.
"""

from app.inference.sugarcane_predictor import PhytoMedicPredictor

__all__ = ["PhytoMedicPredictor"]

if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description="PhytoMedic Sugarcane Leaf Disease Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to leaf image")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--model_type", type=str, default="hybrid", choices=["baseline", "hybrid"])
    args = parser.parse_args()

    predictor = PhytoMedicPredictor(checkpoint_path=args.checkpoint, model_type=args.model_type)
    result = predictor.predict(args.image)
    print(json.dumps(result, indent=2))
