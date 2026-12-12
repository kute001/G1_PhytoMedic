"""
PhytoMedic Multi-Crop Disease Classification - FastAPI Backend API
==================================================================
Serves:
1. Stage 0: Fast Image Quality Check (Resolution, blur, corruption).
2. Stage 1: Sugarcane vs Non-Sugarcane Binary Gating Validator (MobileNetV3-Small).
3. Stage 2: Option A Hybrid (CNN + Transformer) 5-Class Disease Classifier.
4. Cotton Disease Diagnosis Pipeline (4 classes, DenseNet121 / ONNX).
5. Soybean Disease Diagnosis Pipeline (6 classes, DenseNet121 / ViT).
6. Multi-lingual Text-To-Speech (TTS) for farmer advisories.
7. Serves the PhytoMedic interactive web frontend.
"""

import io
import os
import logging
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, status, Response, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from gtts import gTTS

from app.config.sugarcane_config import PhytoMedicConfig
from app.inference.sugarcane_predictor import PhytoMedicPredictor
from app.inference.cotton_predictor import CottonPredictor
from app.inference.soybean_predictor import SoybeanPredictor
from app.services.quality_checker import ImageQualityChecker
from app.services.sugarcane_validator import SugarcaneValidator
from app.api.schemas import HealthResponse, PredictionResponse, TTSRequest

# Set up logging for API monitoring
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("PhytoMedic_API")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Global configuration instance
config = PhytoMedicConfig()

def _first_existing(*paths: str) -> Optional[str]:
    for p in paths:
        if os.path.exists(p):
            return p
    return paths[0] if paths else None

# Paths to trained model checkpoints
DISEASE_CHECKPOINT_PATH = _first_existing(
    os.path.join(PROJECT_ROOT, "models", "sugarcane", "option_a_hybrid_model_best.pth"),
    os.path.join(PROJECT_ROOT, "outputs", "checkpoints", "option_a_hybrid_model_best.pth"),
    os.path.join(PROJECT_ROOT, "outputs", "sugarcane", "checkpoints", "option_a_hybrid_model_best.pth")
)

VALIDATOR_CHECKPOINT_PATH = _first_existing(
    os.path.join(PROJECT_ROOT, "models", "sugarcane", "sugarcane_validator_best.pth"),
    os.path.join(PROJECT_ROOT, "outputs", "checkpoints", "sugarcane_validator_best.pth"),
    os.path.join(PROJECT_ROOT, "outputs", "sugarcane", "checkpoints", "sugarcane_validator_best.pth")
)

COTTON_CHECKPOINT_PATH = _first_existing(
    os.path.join(PROJECT_ROOT, "models", "cotton", "densenet121", "best_model.pth"),
    os.path.join(PROJECT_ROOT, "models", "cotton_densenet121", "best_model.pth")
)

COTTON_ONNX_PATH = _first_existing(
    os.path.join(PROJECT_ROOT, "models", "cotton", "onnx", "cotton_disease_model.onnx"),
    os.path.join(PROJECT_ROOT, "models", "onnx", "cotton_disease_model.onnx")
)

COTTON_MAPPING_PATH = _first_existing(
    os.path.join(PROJECT_ROOT, "datasets", "cotton", "metadata", "class_mapping.json"),
    os.path.join(PROJECT_ROOT, "datasets", "metadata", "class_mapping.json")
)

SOYBEAN_CHECKPOINT_DENSENET = _first_existing(
    os.path.join(PROJECT_ROOT, "models", "soybean", "densenet121", "best_model.pth")
)

SOYBEAN_CHECKPOINT_VIT = _first_existing(
    os.path.join(PROJECT_ROOT, "models", "soybean", "vit", "best_model.pth")
)

SOYBEAN_MAPPING_PATH = _first_existing(
    os.path.join(PROJECT_ROOT, "datasets", "soybean", "metadata", "class_mapping.json")
)

# Global singleton model instances
_predictor_instance: Optional[PhytoMedicPredictor] = None
_validator_instance: Optional[SugarcaneValidator] = None
_cotton_predictor_instance: Optional[Any] = None
_soybean_predictor_instance: Optional[Any] = None


def get_predictor() -> PhytoMedicPredictor:
    """FastAPI dependency for the 5-class disease classifier model."""
    global _predictor_instance
    if _predictor_instance is None:
        if not DISEASE_CHECKPOINT_PATH or not os.path.exists(DISEASE_CHECKPOINT_PATH):
            logger.error(f"Disease model checkpoint not found at: {DISEASE_CHECKPOINT_PATH}")
            raise RuntimeError(f"Checkpoint not found at '{DISEASE_CHECKPOINT_PATH}'.")
        
        logger.info(f"Loading Sugarcane Hybrid Model from: {DISEASE_CHECKPOINT_PATH}")
        _predictor_instance = PhytoMedicPredictor(
            checkpoint_path=DISEASE_CHECKPOINT_PATH,
            model_type="hybrid"
        )
        logger.info("[SUCCESS] PhytoMedic Disease Model loaded into memory.")

    return _predictor_instance


def get_validator() -> SugarcaneValidator:
    """FastAPI dependency for the binary Sugarcane domain gating validator model."""
    global _validator_instance
    if _validator_instance is None:
        if not VALIDATOR_CHECKPOINT_PATH or not os.path.exists(VALIDATOR_CHECKPOINT_PATH):
            logger.error(f"Validator checkpoint not found at: {VALIDATOR_CHECKPOINT_PATH}")
            raise RuntimeError(f"Validator checkpoint not found at '{VALIDATOR_CHECKPOINT_PATH}'.")

        logger.info(f"Loading Sugarcane Gating Validator from: {VALIDATOR_CHECKPOINT_PATH}")
        _validator_instance = SugarcaneValidator(
            checkpoint_path=VALIDATOR_CHECKPOINT_PATH
        )
        logger.info("[SUCCESS] PhytoMedic Gating Validator loaded into memory.")

    return _validator_instance


def get_cotton_predictor():
    """FastAPI dependency for the 4-class cotton disease classifier model."""
    global _cotton_predictor_instance
    if _cotton_predictor_instance is None:
        chk = COTTON_CHECKPOINT_PATH if (COTTON_CHECKPOINT_PATH and os.path.exists(COTTON_CHECKPOINT_PATH)) else None
        onnx_m = COTTON_ONNX_PATH if (COTTON_ONNX_PATH and os.path.exists(COTTON_ONNX_PATH)) else None

        if not chk and not onnx_m:
            logger.warning(f"Cotton model checkpoint not found at: {COTTON_CHECKPOINT_PATH}")
            return None

        logger.info(f"Loading Cotton Disease Predictor (Checkpoint: {chk}, ONNX: {onnx_m})")
        _cotton_predictor_instance = CottonPredictor(
            checkpoint_path=chk,
            onnx_path=onnx_m,
            class_mapping_path=COTTON_MAPPING_PATH
        )
        logger.info("[SUCCESS] Cotton Disease Predictor loaded into memory.")

    return _cotton_predictor_instance


def get_soybean_predictor():
    """FastAPI dependency for the 6-class soybean disease classifier model."""
    global _soybean_predictor_instance
    if _soybean_predictor_instance is None:
        chk = None
        arch = "DenseNet121"
        if SOYBEAN_CHECKPOINT_DENSENET and os.path.exists(SOYBEAN_CHECKPOINT_DENSENET):
            chk = SOYBEAN_CHECKPOINT_DENSENET
            arch = "DenseNet121"
        elif SOYBEAN_CHECKPOINT_VIT and os.path.exists(SOYBEAN_CHECKPOINT_VIT):
            chk = SOYBEAN_CHECKPOINT_VIT
            arch = "ViT-B/16"

        if not chk:
            logger.warning("Soybean model checkpoint not found yet.")
            return None

        logger.info(f"Loading Soybean Disease Predictor (Checkpoint: {chk}, Arch: {arch})")
        _soybean_predictor_instance = SoybeanPredictor(
            checkpoint_path=chk,
            class_mapping_path=SOYBEAN_MAPPING_PATH,
            architecture=arch
        )
        logger.info("[SUCCESS] Soybean Disease Predictor loaded into memory.")

    return _soybean_predictor_instance


# =============================================================================
# Lifespan Context Manager
# =============================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Pre-warms gating validator and crop disease classifiers at server startup.
    """
    logger.info("Initializing PhytoMedic Backend API & Models...")
    get_validator()
    get_predictor()
    if (COTTON_CHECKPOINT_PATH and os.path.exists(COTTON_CHECKPOINT_PATH)) or (COTTON_ONNX_PATH and os.path.exists(COTTON_ONNX_PATH)):
        try:
            get_cotton_predictor()
        except Exception as e:
            logger.warning(f"Deferred Cotton model loading: {e}")
    if (SOYBEAN_CHECKPOINT_DENSENET and os.path.exists(SOYBEAN_CHECKPOINT_DENSENET)) or (SOYBEAN_CHECKPOINT_VIT and os.path.exists(SOYBEAN_CHECKPOINT_VIT)):
        try:
            get_soybean_predictor()
        except Exception as e:
            logger.warning(f"Deferred Soybean model loading: {e}")
    yield
    logger.info("PhytoMedic API server shutting down...")


# =============================================================================
# FastAPI Application Initialization
# =============================================================================
app = FastAPI(
    title="PhytoMedic Multi-Crop Disease Detection API",
    description=(
        "REST API serving the two-stage hierarchical architecture: "
        "Domain validation followed by multi-crop disease diagnosis for Sugarcane, Cotton, and Soybean."
    ),
    version="1.2.0",
    lifespan=lifespan
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_IMAGE_EXTENSIONS = {"jpeg", "jpg", "png", "webp", "bmp"}

STATIC_DIR = os.path.join(PROJECT_ROOT, "static")
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# =============================================================================
# API Endpoints
# =============================================================================

@app.get("/", tags=["Frontend"], summary="Serves the PhytoMedic Web Application Dashboard")
async def root():
    """Serves the PhytoMedic interactive web application frontend."""
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {
        "message": "Welcome to PhytoMedic Leaf Disease Detection API",
        "docs_url": "/docs",
        "health_check": "/health",
        "predict_endpoint": "/predict",
        "supported_crops": ["Sugarcane", "Cotton", "Soybean"],
        "supported_classes": config.classes
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health check endpoint"
)
async def health_check():
    """Returns server operational status."""
    return {"status": "ok"}


@app.post(
    "/tts",
    tags=["Audio / Speech"],
    summary="Generate high-fidelity Marathi or English TTS speech audio stream"
)
async def generate_speech_audio(request: TTSRequest):
    """
    Generates high-quality Marathi (mr) or English (en) speech audio stream (MP3).
    """
    clean_text = (request.text or "").strip()
    if not clean_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Speech text cannot be empty."
        )

    target_lang = "mr" if request.lang == "mr" else "en"
    tld = "co.in" if target_lang == "en" else "com"

    try:
        tts = gTTS(text=clean_text, lang=target_lang, tld=tld, slow=False)
        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        audio_bytes = audio_buffer.getvalue()

        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={
                "Content-Disposition": f"inline; filename=diagnosis_{target_lang}.mp3",
                "Cache-Control": "public, max-age=3600"
            }
        )
    except Exception as e:
        logger.error(f"Error generating TTS audio for lang='{target_lang}': {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Text-to-Speech generation failed: {str(e)}"
        )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Inference"],
    summary="Classify sugarcane, cotton, or soybean leaf disease from an uploaded image"
)
async def predict_disease(
    file: UploadFile = File(..., description="Crop leaf image file (JPEG, PNG, WebP)"),
    crop: str = Form("sugarcane", description="Target crop: 'sugarcane', 'cotton', or 'soybean'"),
    validator: SugarcaneValidator = Depends(get_validator),
    predictor: PhytoMedicPredictor = Depends(get_predictor),
    cotton_predictor: Optional[Any] = Depends(get_cotton_predictor),
    soybean_predictor: Optional[Any] = Depends(get_soybean_predictor)
):
    """
    Executes the crop diagnosis pipeline:
    1. Validates file presence and MIME type.
    2. Stage 0: Fast Mathematical Image Quality Pre-check (Resolution, sharpness/blur, brightness).
    3. Branch by Crop:
       - Soybean: Runs 6-class Soybean disease model.
       - Cotton: Runs 4-class Cotton disease model.
       - Sugarcane: Runs Stage 1 MobileNetV3 gating validation (threshold 0.85), followed by
         Stage 2 5-class hybrid model for verified sugarcane leaves.
    """
    # 1. Validate file presence
    if not file or not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No image file provided in request."
        )

    # 2. Validate file extension / MIME type
    filename_lower = file.filename.lower()
    ext = filename_lower.split(".")[-1] if "." in filename_lower else ""
    if ext not in ALLOWED_IMAGE_EXTENSIONS and not (file.content_type and file.content_type.startswith("image/")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type '{file.content_type or ext}'. Supported image formats: JPEG, PNG, WebP, BMP."
        )

    # 3. Read image bytes into memory
    try:
        image_bytes = await file.read()
        if len(image_bytes) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty (0 bytes)."
            )
        
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except UnidentifiedImageError:
        logger.warning(f"Failed to identify image format for file: {file.filename}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Corrupted or unrecognized image file. Please upload a valid image."
        )
    except Exception as e:
        logger.error(f"Error reading image file '{file.filename}': {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to process image: {str(e)}"
        )

    crop_clean = (crop or "sugarcane").strip().lower()

    # 4. Stage 0: Fast Mathematical Image Quality Pre-check
    quality_ok, quality_reason, quality_msg = ImageQualityChecker.check(image)
    if not quality_ok:
        logger.info(f"Image '{file.filename}' rejected at Stage 0 Quality Filter: {quality_reason}")
        return {
            "status": "rejected",
            "crop": crop_clean.capitalize(),
            "is_sugarcane": False,
            "is_cotton": False,
            "is_soybean": False,
            "gate_confidence": 0.0,
            "rejection_reason": quality_reason,
            "disease": None,
            "confidence": None,
            "class_probabilities": None,
            "message": quality_msg
        }

    # =========================================================================
    # Soybean Inference Branch
    # =========================================================================
    if crop_clean == "soybean":
        gate_result = validator.verify(image)
        if not gate_result["is_sugarcane"]:
            logger.info(
                f"Image '{file.filename}' rejected at Soybean Gating Filter: "
                f"Leaf Confidence: {gate_result['confidence']*100:.2f}% < {gate_result['gate_threshold']*100:.0f}%"
            )
            return {
                "status": "rejected",
                "crop": "Soybean",
                "is_sugarcane": False,
                "is_cotton": False,
                "is_soybean": False,
                "gate_confidence": gate_result["confidence"],
                "rejection_reason": "not_soybean",
                "disease": None,
                "confidence": None,
                "class_probabilities": None,
                "message": "The uploaded image was not recognized as a Soybean leaf. Please upload a clear photo of a Soybean leaf."
            }

        if soybean_predictor is None:
            soybean_predictor = get_soybean_predictor()

        if soybean_predictor is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Soybean Disease Model is currently not loaded or checkpoint is missing."
            )

        try:
            raw_result = soybean_predictor.predict(image)
        except Exception as e:
            logger.error(f"Inference error on Soybean image '{file.filename}': {e}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An error occurred during soybean disease diagnosis."
            )

        response_data = {
            "status": "success",
            "crop": "Soybean",
            "is_sugarcane": False,
            "is_cotton": False,
            "is_soybean": True,
            "gate_confidence": gate_result["confidence"],
            "rejection_reason": None,
            "disease": raw_result["predicted_class"],
            "confidence": raw_result["confidence"],
            "class_probabilities": raw_result["class_probabilities"],
            "message": "Soybean leaf analyzed successfully."
        }

        logger.info(
            f"Soybean pipeline complete for '{file.filename}' -> "
            f"Disease: {response_data['disease']} ({response_data['confidence']*100:.2f}%)"
        )
        return response_data

    # =========================================================================
    # Cotton Inference Branch
    # =========================================================================
    if crop_clean == "cotton":
        gate_result = validator.verify(image)
        if not gate_result["is_sugarcane"]:
            logger.info(
                f"Image '{file.filename}' rejected at Cotton Gating Filter: "
                f"Leaf Confidence: {gate_result['confidence']*100:.2f}% < {gate_result['gate_threshold']*100:.0f}%"
            )
            return {
                "status": "rejected",
                "crop": "Cotton",
                "is_sugarcane": False,
                "is_cotton": False,
                "is_soybean": False,
                "gate_confidence": gate_result["confidence"],
                "rejection_reason": "not_cotton",
                "disease": None,
                "confidence": None,
                "class_probabilities": None,
                "message": "The uploaded image was not recognized as a Cotton leaf. Please upload a clear photo of a Cotton leaf."
            }

        if cotton_predictor is None:
            cotton_predictor = get_cotton_predictor()

        if cotton_predictor is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Cotton Disease Model is currently not loaded or checkpoint is missing."
            )

        try:
            raw_result = cotton_predictor.predict(image)
        except Exception as e:
            logger.error(f"Inference error on Cotton image '{file.filename}': {e}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An error occurred during cotton disease diagnosis."
            )

        response_data = {
            "status": "success",
            "crop": "Cotton",
            "is_sugarcane": False,
            "is_cotton": True,
            "is_soybean": False,
            "gate_confidence": gate_result["confidence"],
            "rejection_reason": None,
            "disease": raw_result["predicted_class"],
            "confidence": raw_result["confidence"],
            "class_probabilities": raw_result["class_probabilities"],
            "message": "Cotton leaf analyzed successfully."
        }

        logger.info(
            f"Cotton pipeline complete for '{file.filename}' -> "
            f"Disease: {response_data['disease']} ({response_data['confidence']*100:.2f}%)"
        )
        return response_data

    # =========================================================================
    # Sugarcane Inference Branch
    # =========================================================================
    gate_result = validator.verify(image)
    if not gate_result["is_sugarcane"]:
        logger.info(
            f"Image '{file.filename}' rejected at Stage 1 Gating Filter: "
            f"Sugarcane Confidence: {gate_result['confidence']*100:.2f}% < {gate_result['gate_threshold']*100:.0f}%"
        )
        return {
            "status": "rejected",
            "crop": "Sugarcane",
            "is_sugarcane": False,
            "is_cotton": False,
            "is_soybean": False,
            "gate_confidence": gate_result["confidence"],
            "rejection_reason": "not_sugarcane",
            "disease": None,
            "confidence": None,
            "class_probabilities": None,
            "message": "The uploaded image was not recognized as a Sugarcane leaf. Please upload a clear photo of a Sugarcane leaf."
        }

    try:
        raw_result = predictor.predict(image)
    except Exception as e:
        logger.error(f"Inference error on verified image '{file.filename}': {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred during disease diagnosis."
        )

    response_data = {
        "status": "success",
        "crop": "Sugarcane",
        "is_sugarcane": True,
        "is_cotton": False,
        "is_soybean": False,
        "gate_confidence": gate_result["confidence"],
        "rejection_reason": None,
        "disease": raw_result["predicted_class"],
        "confidence": raw_result["confidence"],
        "class_probabilities": raw_result["class_probabilities"],
        "message": "Sugarcane leaf verified and classified successfully."
    }

    logger.info(
        f"Sugarcane pipeline complete for '{file.filename}' -> "
        f"Gating: {gate_result['confidence']*100:.1f}% | "
        f"Disease: {response_data['disease']} ({response_data['confidence']*100:.2f}%)"
    )

    return response_data


# Local execution
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.api.app:app", host="127.0.0.1", port=8000, reload=True)
