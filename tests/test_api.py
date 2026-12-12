"""
PhytoMedic Sugarcane Disease Classification - Backend API Test Suite
====================================================================
Validates all FastAPI endpoints:
1. GET /health: Health status check
2. GET /: API metadata check
3. POST /predict: Valid sugarcane leaf image prediction & schema validation
4. POST /predict: Invalid / corrupted image rejection (HTTP 400)
5. POST /predict: Empty file rejection (HTTP 400)
"""

import io
import os
import sys
from PIL import Image
import pytest

# Ensure root directory is on Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from app import app
from config import PhytoMedicConfig


config = PhytoMedicConfig()


@pytest.fixture(scope="module")
def client():
    """
    Creates a TestClient with lifespan events triggered
    so the model is loaded once for all tests.
    """
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    """Verifies that GET /health returns HTTP 200 and {'status': 'ok'}."""
    response = client.get("/health")
    assert response.status_code == 200, f"Expected 200, got {response.status_code}"
    data = response.json()
    assert data == {"status": "ok"}, f"Unexpected health response: {data}"
    print("✅ GET /health test passed.")


def test_root_endpoint(client):
    """Verifies that GET / serves the PhytoMedic Web App HTML."""
    response = client.get("/")
    assert response.status_code == 200
    assert "PhytoMedic" in response.text
    print("✅ GET / test passed.")



def test_predict_valid_image(client):
    """
    Verifies that POST /predict correctly processes a valid sugarcane image
    and returns the exact required schema.
    """
    sample_dir = os.path.join(config.data_dir, "Healthy")
    if os.path.exists(sample_dir) and len(os.listdir(sample_dir)) > 0:
        sample_file = os.path.join(sample_dir, os.listdir(sample_dir)[0])
    else:
        sample_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static", "samples", "healthy_sample.jpeg")

    with open(sample_file, "rb") as f:
        response = client.post(
            "/predict",
            files={"file": (os.path.basename(sample_file), f, "image/jpeg")}
        )

    assert response.status_code == 200, f"Predict failed with {response.status_code}: {response.text}"
    data = response.json()

    # Verify required keys
    assert data["status"] == "success"
    assert data["is_sugarcane"] is True
    assert data["crop"] == "Sugarcane", f"Expected crop 'Sugarcane', got '{data.get('crop')}'"
    assert data["disease"] in config.classes, f"Unexpected disease: '{data.get('disease')}'"
    assert isinstance(data["confidence"], (float, int)), "Confidence must be float"
    assert 0.0 <= data["confidence"] <= 1.0, f"Confidence out of bounds: {data['confidence']}"
    
    # Verify probability distribution
    probs = data["class_probabilities"]
    assert len(probs) == 5, f"Expected 5 class probabilities, got {len(probs)}"
    for c in config.classes:
        assert c in probs, f"Class '{c}' missing from probabilities"
        assert 0.0 <= probs[c] <= 1.0

    # Probabilities should sum to approximately 1.0
    prob_sum = sum(probs.values())
    assert 0.98 <= prob_sum <= 1.02, f"Probabilities sum {prob_sum} deviates from 1.0"

    print(f"✅ POST /predict passed -> Disease: {data['disease']} ({data['confidence'] * 100:.2f}%)")


def test_predict_real_dataset_image(client):
    """
    Verifies that POST /predict correctly processes a real sugarcane leaf image from the dataset.
    """
    # Look for a sample image from the dataset or fallback
    sample_dir = os.path.join(config.data_dir, "RedRot")
    if os.path.exists(sample_dir) and len(os.listdir(sample_dir)) > 0:
        sample_file = os.path.join(sample_dir, os.listdir(sample_dir)[0])
    elif os.path.exists(config.data_dir) and len(os.listdir(config.data_dir)) > 0:
        sub = os.path.join(config.data_dir, os.listdir(config.data_dir)[0])
        sample_file = os.path.join(sub, os.listdir(sub)[0])
    else:
        sample_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static", "samples", "redrot_sample.jpeg")
    
    with open(sample_file, "rb") as f:
        response = client.post(
            "/predict",
            files={"file": (os.path.basename(sample_file), f, "image/jpeg")}
        )

    assert response.status_code == 200, f"Real image prediction failed: {response.text}"
    data = response.json()
    assert data["crop"] == "Sugarcane"
    assert data["disease"] in config.classes
    assert data["confidence"] > 0.0
    print(f"✅ POST /predict (Real Dataset Image) passed -> {os.path.basename(sample_file)}: {data['disease']} ({data['confidence'] * 100:.2f}%)")


def test_predict_invalid_file(client):
    """Verifies that non-image files are rejected with HTTP 400."""
    text_buffer = io.BytesIO(b"This is not a picture of a leaf.")
    response = client.post(
        "/predict",
        files={"file": ("notes.txt", text_buffer, "text/plain")}
    )
    assert response.status_code == 400, f"Expected 400 for text file, got {response.status_code}"
    print("✅ POST /predict (Invalid File Rejection) passed.")


def test_predict_empty_file(client):
    """Verifies that empty files are rejected with HTTP 400."""
    empty_buffer = io.BytesIO(b"")
    response = client.post(
        "/predict",
        files={"file": ("empty.jpg", empty_buffer, "image/jpeg")}
    )
    assert response.status_code == 400, f"Expected 400 for empty file, got {response.status_code}"
    print("✅ POST /predict (Empty File Rejection) passed.")


if __name__ == "__main__":
    pytest.main(["-v", __file__])
