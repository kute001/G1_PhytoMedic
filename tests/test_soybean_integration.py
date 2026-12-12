"""
PhytoMedic Soybean Integration & Multi-Crop Verification Test Suite
==================================================================
Tests:
1. Server operational health check (/health)
2. Soybean disease diagnosis endpoint POST /predict with crop="soybean"
3. Sugarcane disease diagnosis backward compatibility (POST /predict with crop="sugarcane")
4. Cotton disease diagnosis backward compatibility (POST /predict with crop="cotton")
5. Stage 0 image quality filter (low resolution / corrupted)
6. Text-to-Speech audio synthesis for Soybean advisories in English & Marathi (/tts)
7. Agronomic knowledge base validation (backend/knowledge/soybean_diseases.json)
8. Frontend localization consistency (en.json and mr.json)
"""

import os
import sys
import json
import io
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from app import app

SOYBEAN_CLASSES = [
    "Healthy",
    "Rust",
    "Mosaic Virus",
    "Septoria Brown Spot",
    "Frogeye Leaf Spot",
    "Caterpillar/Semilooper Pest Attack"
]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    """Verifies server operational status."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_soybean_leaf_sample(client):
    """Verifies Soybean prediction returns status='success', crop='Soybean', and 6-class probabilities."""
    sample_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "static", "samples", "soybean_rust_sample.jpg"
    )
    if not os.path.exists(sample_path):
        pytest.skip(f"Soybean sample not found at: {sample_path}")

    with open(sample_path, "rb") as f:
        response = client.post(
            "/predict",
            files={"file": ("soybean_rust_sample.jpg", f, "image/jpeg")},
            data={"crop": "soybean"}
        )

    assert response.status_code == 200, f"Soybean predict failed: {response.text}"
    data = response.json()

    assert data["status"] == "success"
    assert data["crop"] == "Soybean"
    assert data["is_soybean"] is True
    assert data["is_sugarcane"] is False
    assert data["disease"] in SOYBEAN_CLASSES
    assert data["confidence"] > 0.0
    assert isinstance(data["class_probabilities"], dict)
    assert len(data["class_probabilities"]) == 6
    for c in SOYBEAN_CLASSES:
        assert c in data["class_probabilities"]


def test_predict_cotton_backward_compatibility(client):
    """Verifies Cotton diagnosis continues working seamlessly without regression."""
    sample_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "static", "samples", "cotton_bacterial_blight_sample.jpg"
    )
    if not os.path.exists(sample_path):
        pytest.skip("Cotton test sample not available.")

    with open(sample_path, "rb") as f:
        response = client.post(
            "/predict",
            files={"file": ("cotton_bacterial.jpg", f, "image/jpeg")},
            data={"crop": "cotton"}
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["crop"] == "Cotton"
    assert data["is_cotton"] is True


def test_predict_sugarcane_backward_compatibility(client):
    """Verifies Sugarcane diagnosis continues working seamlessly without regression."""
    sample_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "static", "samples", "healthy_sample.jpeg"
    )
    if not os.path.exists(sample_path):
        pytest.skip("Sugarcane test sample not available.")

    with open(sample_path, "rb") as f:
        response = client.post(
            "/predict",
            files={"file": ("healthy_cane.jpeg", f, "image/jpeg")},
            data={"crop": "sugarcane"}
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["crop"] == "Sugarcane"
    assert data["is_sugarcane"] is True


def test_image_quality_filter_rejection(client):
    """Verifies Stage 0 fast quality checker rejects low-resolution images."""
    tiny_img = Image.new("RGB", (10, 10), color="green")
    img_byte_arr = io.BytesIO()
    tiny_img.save(img_byte_arr, format="JPEG")
    img_bytes = img_byte_arr.getvalue()

    response = client.post(
        "/predict",
        files={"file": ("tiny.jpg", img_bytes, "image/jpeg")},
        data={"crop": "soybean"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "rejected"
    assert data["rejection_reason"] == "low_resolution"


def test_tts_endpoint_english_and_marathi(client):
    """Verifies /tts endpoint returns valid audio MP3 stream for both languages."""
    # English test
    resp_en = client.post(
        "/tts",
        json={"text": "Soybean disease diagnosis: Rust detected.", "lang": "en"}
    )
    assert resp_en.status_code == 200
    assert resp_en.headers["content-type"] == "audio/mpeg"
    assert len(resp_en.content) > 100

    # Marathi test
    resp_mr = client.post(
        "/tts",
        json={"text": "सोयाबीन रोग निदान: तांबेरा रोग आढळला आहे.", "lang": "mr"}
    )
    assert resp_mr.status_code == 200
    assert resp_mr.headers["content-type"] == "audio/mpeg"
    assert len(resp_mr.content) > 100


def test_soybean_knowledge_base():
    """Verifies backend/knowledge/soybean_diseases.json has all required fields."""
    kb_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "backend", "knowledge", "soybean_diseases.json"
    )
    assert os.path.exists(kb_path), f"Knowledge base missing at {kb_path}"

    with open(kb_path, "r", encoding="utf-8") as f:
        kb = json.load(f)

    required_fields = [
        "name", "name_mr", "description", "description_mr",
        "symptoms", "symptoms_mr", "diagnosis", "diagnosis_mr",
        "management", "management_mr", "prevention", "prevention_mr",
        "things_to_avoid", "things_to_avoid_mr"
    ]

    for c in SOYBEAN_CLASSES:
        assert c in kb, f"Class {c} missing from soybean_diseases.json"
        for field in required_fields:
            assert field in kb[c], f"Field {field} missing for class {c}"
            assert len(kb[c][field].strip()) > 0


def test_localization_files():
    """Verifies en.json and mr.json contain soybean translations."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    en_path = os.path.join(base_dir, "static", "locales", "en.json")
    mr_path = os.path.join(base_dir, "static", "locales", "mr.json")

    with open(en_path, "r", encoding="utf-8") as f:
        en = json.load(f)
    with open(mr_path, "r", encoding="utf-8") as f:
        mr = json.load(f)

    assert "soybean" in en["cropsSection"]
    assert "soybean" in mr["cropsSection"]
    assert en["cropsSection"]["soybean"]["name"] == "Soybean"
    assert mr["cropsSection"]["soybean"]["name"] == "सोयाबीन"

    # Rejection localization keys parity
    for crop_key in ["badgeSugarcane", "badgeCotton", "badgeSoybean", "notSugarcane", "notCotton", "notSoybean", "actionSugarcane", "actionCotton", "actionSoybean"]:
        assert crop_key in en["rejection"], f"Missing {crop_key} in en.json rejection"
        assert crop_key in mr["rejection"], f"Missing {crop_key} in mr.json rejection"

    # Workspace crop titles & subtitles parity
    for crop_ws_key in ["titleSugarcane", "titleCotton", "titleSoybean", "subtitleSugarcane", "subtitleCotton", "subtitleSoybean"]:
        assert crop_ws_key in en["workspace"], f"Missing {crop_ws_key} in en.json workspace"
        assert crop_ws_key in mr["workspace"], f"Missing {crop_ws_key} in mr.json workspace"


def test_soybean_non_leaf_gating_rejection(client):
    """Verifies that non-leaf images (documents, objects) are intercepted by Soybean gating filter."""
    sample_doc = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "static", "samples", "test_document.jpg"
    )
    if not os.path.exists(sample_doc):
        pytest.skip("Test document sample not found.")

    with open(sample_doc, "rb") as f:
        response = client.post(
            "/predict",
            files={"file": ("invoice.jpg", f, "image/jpeg")},
            data={"crop": "soybean"}
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "rejected"
    assert data["crop"] == "Soybean"
    assert data["is_soybean"] is False
    assert data["rejection_reason"] == "not_soybean"
    assert "not recognized as a Soybean leaf" in data["message"]


def test_cotton_non_leaf_gating_rejection(client):
    """Verifies that non-leaf images (documents, objects) are intercepted by Cotton gating filter."""
    sample_doc = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "static", "samples", "test_document.jpg"
    )
    if not os.path.exists(sample_doc):
        pytest.skip("Test document sample not found.")

    with open(sample_doc, "rb") as f:
        response = client.post(
            "/predict",
            files={"file": ("invoice.jpg", f, "image/jpeg")},
            data={"crop": "cotton"}
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "rejected"
    assert data["crop"] == "Cotton"
    assert data["is_cotton"] is False
    assert data["rejection_reason"] == "not_cotton"
    assert "not recognized as a Cotton leaf" in data["message"]

