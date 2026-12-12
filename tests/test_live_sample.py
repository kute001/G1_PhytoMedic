"""
Quick live verification script for all 5 Sugarcane disease classes.
"""
import os
import sys
import pytest
from fastapi.testclient import TestClient

# Ensure root directory is on Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app
from config import PhytoMedicConfig

client = TestClient(app)
config = PhytoMedicConfig()
dataset_dir = config.data_dir
classes = ["Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]


def test_live_inference_across_all_sugarcane_classes():
    """Live FastAPI inference test across all 5 sugarcane disease classes."""
    # Test GET /health
    health_res = client.get("/health")
    assert health_res.status_code == 200 and health_res.json() == {"status": "ok"}

    # Test POST /predict on all classes
    for cls in classes:
        cls_dir = os.path.join(dataset_dir, cls)
        if not os.path.exists(cls_dir) or len(os.listdir(cls_dir)) == 0:
            pytest.skip(f"Class dir {cls_dir} not found")
        sample_img = os.listdir(cls_dir)[0]
        img_path = os.path.join(cls_dir, sample_img)
        
        with open(img_path, "rb") as f:
            res = client.post("/predict", files={"file": (sample_img, f, "image/jpeg")})
        
        assert res.status_code == 200, f"Failed for {cls}: {res.text}"
        data = res.json()
        
        pred_cls = data["disease"]
        conf = data["confidence"]
        probs = data["class_probabilities"]
        
        assert pred_cls in classes
        assert 0.0 <= conf <= 1.0
        assert isinstance(probs, dict)


if __name__ == "__main__":
    test_live_inference_across_all_sugarcane_classes()
    print("\n[SUCCESS] ALL LIVE ENDPOINT TESTS PASSED SUCCESSFULLY!")
