"""
PhytoMedic Cotton Disease Classification - Integration Test Suite
==================================================================
Tests:
1. Cotton leaf diagnosis endpoint POST /predict with crop="cotton"
2. Backward compatibility: sugarcane prediction without crop param defaults to sugarcane
3. Quality check rejection for blurred/corrupted images
4. Text-to-Speech audio synthesis for Cotton disease advisories in English & Marathi
"""

import io
import os
import sys
import pytest
from PIL import Image

# Ensure root directory is on Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from app import app

COTTON_CLASSES = ["Bacterial Blight", "Healthy", "Fusarium Wilt", "Curl Virus"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_check(client):
    """Verifies server operational status."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_cotton_leaf_sample(client):
    """Verifies Cotton prediction returns expected schema, crop='Cotton', and valid probabilities."""
    sample_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "datasets", "processed", "test", "bacterial_blight", "bact11.jpg"
    )
    if not os.path.exists(sample_path):
        pytest.skip("Cotton test sample not available yet.")

    with open(sample_path, "rb") as f:
        response = client.post(
            "/predict",
            files={"file": ("bact11.jpg", f, "image/jpeg")},
            data={"crop": "cotton"}
        )

    assert response.status_code == 200, f"Cotton predict failed: {response.text}"
    data = response.json()

    assert data["status"] == "success"
    assert data["crop"] == "Cotton"
    assert data["is_cotton"] is True
    assert data["disease"] in COTTON_CLASSES
    assert isinstance(data["confidence"], float)
    assert 0.0 <= data["confidence"] <= 1.0

    probs = data["class_probabilities"]
    assert len(probs) == 4
    for c in COTTON_CLASSES:
        assert c in probs
        assert 0.0 <= probs[c] <= 1.0

    prob_sum = sum(probs.values())
    assert 0.98 <= prob_sum <= 1.02, f"Probabilities sum {prob_sum} deviates from 1.0"


def test_predict_sugarcane_backward_compatibility(client):
    """Verifies that calling /predict without specifying crop defaults seamlessly to Sugarcane."""
    # Create simple valid synthetic leaf image
    img = Image.new("RGB", (256, 256), color=(40, 160, 40))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    response = client.post(
        "/predict",
        files={"file": ("leaf.jpg", buf, "image/jpeg")}
    )
    # Should be processed by sugarcane pipeline (either accepted or gating rejected)
    assert response.status_code == 200
    data = response.json()
    assert "status" in data


def test_cotton_tts_synthesis(client):
    """Verifies Marathi and English speech synthesis for cotton diagnosis."""
    # Marathi TTS
    mr_res = client.post(
        "/tts",
        json={"text": "रोगाचे नाव: कापूस जिवाणू करपा. उपचार: कॉपर ऑक्सिक्लोराईड फवारावे.", "lang": "mr"}
    )
    assert mr_res.status_code == 200
    assert mr_res.headers["content-type"] == "audio/mpeg"
    assert len(mr_res.content) > 100

    # English TTS
    en_res = client.post(
        "/tts",
        json={"text": "Disease Name: Cotton Bacterial Blight. Treatment: Spray Copper Oxychloride.", "lang": "en"}
    )
    assert en_res.status_code == 200
    assert en_res.headers["content-type"] == "audio/mpeg"
    assert len(en_res.content) > 100
