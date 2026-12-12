"""
PhytoMedic Sugarcane Disease Classification - Localization Test Suite
======================================================================
Validates:
1. Structural integrity and 100% key parity between English (en.json) and Marathi (mr.json) locales.
2. Exact preservation of internal ML class keys (Healthy, Mosaic, RedRot, Rust, Yellow).
3. Completeness of localized Agronomic Advisory and Botanical Reference Guides.
4. FastAPI Backend language-agnostic behavior (ML model returns internal keys).
5. HTML data-i18n markup completeness and presence of Language Switcher.
"""

import os
import io
import sys
import json
import pytest
from PIL import Image

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from app import app
from config import PhytoMedicConfig

CONFIG = PhytoMedicConfig()
LOCALES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static", "locales")
STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def get_all_leaf_keys(d, parent_key=""):
    """Recursively extracts all nested keys in dot notation."""
    keys = set()
    for k, v in d.items():
        full_key = f"{parent_key}.{k}" if parent_key else k
        if isinstance(v, dict):
            keys.update(get_all_leaf_keys(v, full_key))
        else:
            keys.add(full_key)
    return keys


def test_locale_files_exist():
    """Verify that en.json and mr.json exist in static/locales/."""
    en_path = os.path.join(LOCALES_DIR, "en.json")
    mr_path = os.path.join(LOCALES_DIR, "mr.json")
    assert os.path.exists(en_path), f"en.json not found at {en_path}"
    assert os.path.exists(mr_path), f"mr.json not found at {mr_path}"


def test_locale_json_parity():
    """Verify 100% key parity between English and Marathi locale dictionaries."""
    en_path = os.path.join(LOCALES_DIR, "en.json")
    mr_path = os.path.join(LOCALES_DIR, "mr.json")

    with open(en_path, "r", encoding="utf-8") as f:
        en_data = json.load(f)

    with open(mr_path, "r", encoding="utf-8") as f:
        mr_data = json.load(f)

    en_keys = get_all_leaf_keys(en_data)
    mr_keys = get_all_leaf_keys(mr_data)

    missing_in_mr = en_keys - mr_keys
    missing_in_en = mr_keys - en_keys

    assert not missing_in_mr, f"Keys missing in Marathi locale: {missing_in_mr}"
    assert not missing_in_en, f"Keys missing in English locale: {missing_in_en}"
    assert len(en_keys) == len(mr_keys), "Mismatch in total translation key count."


def test_internal_disease_classes_preservation():
    """Ensure internal ML class identifiers are identical in advisory and diseaseNames dictionaries."""
    en_path = os.path.join(LOCALES_DIR, "en.json")
    mr_path = os.path.join(LOCALES_DIR, "mr.json")

    for path in [en_path, mr_path]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert "diseaseNames" in data
        assert "advisory" in data

        for cls_name in CONFIG.classes:
            assert cls_name in data["diseaseNames"], f"Missing class '{cls_name}' in diseaseNames ({path})"
            assert cls_name in data["advisory"], f"Missing class '{cls_name}' in advisory ({path})"
            
            # Advisory must contain all required fields
            adv = data["advisory"][cls_name]
            for required_field in ["title", "severity", "badgeText", "pathogen", "symptoms", "remedy"]:
                assert required_field in adv, f"Field '{required_field}' missing in advisory for '{cls_name}' ({path})"
                assert len(adv[required_field].strip()) > 0, f"Field '{required_field}' is empty for '{cls_name}' ({path})"


def test_marathi_devanagari_characters():
    """Verify that mr.json contains authentic Marathi Devanagari text."""
    mr_path = os.path.join(LOCALES_DIR, "mr.json")
    with open(mr_path, "r", encoding="utf-8") as f:
        mr_data = json.load(f)

    # Check key representative Marathi disease names
    assert "निरोगी" in mr_data["diseaseNames"]["Healthy"]
    assert "मोझॅक" in mr_data["diseaseNames"]["Mosaic"]
    assert "कुज" in mr_data["diseaseNames"]["RedRot"]
    assert "तांबेरा" in mr_data["diseaseNames"]["Rust"]
    assert "पिवळा" in mr_data["diseaseNames"]["Yellow"]


def test_backend_ml_independence(client):
    """
    Verify that the ML backend returns standard internal English disease keys
    and numeric distributions independent of frontend locale.
    """
    sample_dir = os.path.join(CONFIG.data_dir, "Healthy")
    sample_file = os.path.join(sample_dir, os.listdir(sample_dir)[0])

    with open(sample_file, "rb") as f:
        response = client.post(
            "/predict",
            files={"file": (os.path.basename(sample_file), f, "image/jpeg")}
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["is_sugarcane"] is True
    assert data["crop"] == "Sugarcane"
    assert data["disease"] in CONFIG.classes
    assert isinstance(data["confidence"], (float, int))
    assert all(c in data["class_probabilities"] for c in CONFIG.classes)


def test_html_and_js_assets_exist():
    """Verify that all required frontend assets are present."""
    assert os.path.exists(os.path.join(STATIC_DIR, "index.html"))
    assert os.path.exists(os.path.join(STATIC_DIR, "app.js"))
    assert os.path.exists(os.path.join(STATIC_DIR, "i18n.js"))
    assert os.path.exists(os.path.join(STATIC_DIR, "styles.css"))

    with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as f:
        html_content = f.read()

    # Verify Language Switcher markup
    assert 'id="language-switcher"' in html_content
    assert 'data-lang="en"' in html_content
    assert 'data-lang="mr"' in html_content
    assert 'English' in html_content
    assert 'मराठी' in html_content

    # Verify Low Confidence Warning markup
    assert 'id="low-confidence-banner"' in html_content

    # Verify i18n script import
    assert '<script src="/static/i18n.js"></script>' in html_content


if __name__ == "__main__":
    pytest.main(["-v", __file__])
