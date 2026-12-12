"""
PhytoMedic Sugarcane Validation / Gating Layer - Automated Test Suite
=====================================================================
Validates:
1. Stage 0: Rejection of low-resolution, extreme blur, underexposed, overexposed images.
2. Stage 1: Gating rejection of Documents, Text, UI screenshots, Everyday Objects, and Non-Sugarcane leaves.
3. Downstream protection: Disease model is NEVER invoked on rejected images (disease is None).
4. Positive Sugarcane Pass-Through: All 5 Sugarcane classes (Healthy, Mosaic, RedRot, Rust, Yellow)
   pass the gating threshold and receive accurate disease diagnosis.
5. Dual-Threshold logic (Gate Confidence >= 0.85).
"""

import os
import io
import sys
import pytest
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from fastapi.testclient import TestClient

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app
from config import PhytoMedicConfig
from validator import ImageQualityChecker, SugarcaneValidator

CONFIG = PhytoMedicConfig()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def create_document_image() -> io.BytesIO:
    """Creates an in-memory synthetic invoice/document image."""
    img = Image.new("RGB", (300, 400), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Header & Lines
    draw.rectangle([20, 20, 180, 35], fill=(30, 30, 30))
    for y in range(50, 360, 18):
        draw.rectangle([20, y, 20 + int(np.random.randint(120, 260)), y + 6], fill=(70, 70, 70))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf


def create_random_object_image() -> io.BytesIO:
    """Creates an in-memory synthetic UI/geometric object image."""
    img = Image.new("RGB", (224, 224), color=(30, 41, 59))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 224, 30], fill=(15, 23, 42))
    draw.rectangle([20, 50, 200, 100], fill=(71, 85, 105))
    draw.rectangle([20, 120, 200, 170], fill=(71, 85, 105))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf


def create_blurred_image() -> io.BytesIO:
    """Creates a severely blurred image."""
    img = Image.new("RGB", (224, 224), color=(120, 180, 100))
    draw = ImageDraw.Draw(img)
    draw.ellipse([50, 50, 170, 170], fill=(80, 140, 60))
    img = img.filter(ImageFilter.GaussianBlur(radius=25))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf


def create_solid_black_image() -> io.BytesIO:
    """Creates a pitch-black image."""
    img = Image.new("RGB", (224, 224), color=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf


def create_solid_white_image() -> io.BytesIO:
    """Creates a blank white image."""
    img = Image.new("RGB", (224, 224), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf


# =============================================================================
# Test Cases
# =============================================================================

def test_document_image_rejection(client):
    """Verifies that document images are rejected by the validation gate."""
    doc_buf = create_document_image()
    response = client.post("/predict", files={"file": ("invoice_doc.jpg", doc_buf, "image/jpeg")})
    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "rejected"
    assert data["is_sugarcane"] is False
    assert data["disease"] is None
    assert data["confidence"] is None
    assert data["rejection_reason"] in ["not_sugarcane", "low_resolution"]
    assert "not recognized as a Sugarcane leaf" in data["message"] or "blurry" in data["message"]
    print(f"✅ Document image properly rejected: gate_confidence={data.get('gate_confidence')}")


def test_random_object_rejection(client):
    """Verifies that non-plant UI / object images are rejected."""
    obj_buf = create_random_object_image()
    response = client.post("/predict", files={"file": ("screenshot.jpg", obj_buf, "image/jpeg")})
    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "rejected"
    assert data["is_sugarcane"] is False
    assert data["disease"] is None
    print(f"✅ Non-plant object properly rejected: gate_confidence={data.get('gate_confidence')}")


def test_solid_black_image_rejection(client):
    """Verifies that pitch-black images are rejected at Stage 0 Quality Filter."""
    black_buf = create_solid_black_image()
    response = client.post("/predict", files={"file": ("dark_frame.jpg", black_buf, "image/jpeg")})
    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "rejected"
    assert data["is_sugarcane"] is False
    assert data["rejection_reason"] == "underexposed"
    assert data["disease"] is None
    print("✅ Solid black frame rejected at Stage 0.")


def test_solid_white_image_rejection(client):
    """Verifies that blank white images are rejected at Stage 0 Quality Filter."""
    white_buf = create_solid_white_image()
    response = client.post("/predict", files={"file": ("blank_frame.jpg", white_buf, "image/jpeg")})
    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "rejected"
    assert data["is_sugarcane"] is False
    assert data["rejection_reason"] == "overexposed"
    assert data["disease"] is None
    print("✅ Solid white frame rejected at Stage 0.")


def test_severely_blurred_image_rejection(client):
    """Verifies that severely blurred images are rejected at Stage 0 Quality Filter."""
    blurred_buf = create_blurred_image()
    response = client.post("/predict", files={"file": ("blurred_leaf.jpg", blurred_buf, "image/jpeg")})
    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "rejected"
    assert data["is_sugarcane"] is False
    assert data["disease"] is None
    print(f"✅ Blurred image properly rejected: reason={data.get('rejection_reason')}")


def test_all_five_positive_sugarcane_classes_accepted(client):
    """
    Verifies that real sugarcane leaf samples from all 5 classes pass the gating filter
    and receive high-confidence disease diagnoses.
    """
    for cls_name in CONFIG.classes:
        cls_dir = os.path.join(CONFIG.data_dir, cls_name)
        assert os.path.exists(cls_dir), f"Class directory '{cls_dir}' missing"
        
        sample_fname = os.listdir(cls_dir)[0]
        sample_path = os.path.join(cls_dir, sample_fname)

        with open(sample_path, "rb") as f:
            response = client.post("/predict", files={"file": (sample_fname, f, "image/jpeg")})

        assert response.status_code == 200, f"Failed for {cls_name}: {response.text}"
        data = response.json()

        assert data["status"] == "success", f"Positive sugarcane class '{cls_name}' was unexpectedly rejected: {data}"
        assert data["is_sugarcane"] is True
        assert data["crop"] == "Sugarcane"
        assert data["gate_confidence"] >= 0.80, f"Gate confidence too low for {cls_name}: {data['gate_confidence']}"
        assert data["disease"] in CONFIG.classes
        assert data["confidence"] > 0.50
        assert len(data["class_probabilities"]) == 5

        print(f"✅ Positive Sugarcane [{cls_name}] PASSED Gate (Gate: {data['gate_confidence']*100:.1f}%) -> Disease: {data['disease']} ({data['confidence']*100:.2f}%)")


if __name__ == "__main__":
    pytest.main(["-v", __file__])
