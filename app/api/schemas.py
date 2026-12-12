"""
PhytoMedic API Schemas (Pydantic Models)
========================================
Defines standard request/response data contracts for health checks,
disease inference, and Text-to-Speech audio synthesis.
"""

from typing import Dict, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response schema."""
    status: str = Field(default="ok", json_schema_extra={"example": "ok"})


class PredictionResponse(BaseModel):
    """
    Standardized disease prediction & validation response schema across all supported crops.
    """
    status: str = Field(
        default="success",
        description="Prediction status ('success' or 'rejected')",
        json_schema_extra={"example": "success"}
    )
    crop: str = Field(
        default="Sugarcane",
        description="Target crop type ('Sugarcane', 'Cotton', or 'Soybean')",
        json_schema_extra={"example": "Sugarcane"}
    )
    is_sugarcane: Optional[bool] = Field(
        default=True,
        description="True if passed sugarcane validation gate",
        json_schema_extra={"example": True}
    )
    is_cotton: Optional[bool] = Field(
        default=False,
        description="True if cotton leaf was processed",
        json_schema_extra={"example": False}
    )
    is_soybean: Optional[bool] = Field(
        default=False,
        description="True if soybean leaf was processed",
        json_schema_extra={"example": False}
    )
    gate_confidence: Optional[float] = Field(
        default=None,
        description="Gating probability score",
        json_schema_extra={"example": 0.992}
    )
    rejection_reason: Optional[str] = Field(
        default=None,
        description="Reason if rejected",
        json_schema_extra={"example": None}
    )
    disease: Optional[str] = Field(
        default=None,
        description="Predicted disease class name",
        json_schema_extra={"example": "RedRot"}
    )
    confidence: Optional[float] = Field(
        default=None,
        description="Confidence score for predicted class",
        json_schema_extra={"example": 0.978}
    )
    class_probabilities: Optional[Dict[str, float]] = Field(
        default=None,
        description="Softmax probability distribution across disease classes"
    )
    message: Optional[str] = Field(
        default=None,
        description="User-facing status message"
    )


class TTSRequest(BaseModel):
    """Text-to-Speech synthesis request schema."""
    text: str = Field(
        ...,
        description="Text content to speak",
        json_schema_extra={"example": "रोगाचे नाव: लाल कुज रोग."}
    )
    lang: str = Field(
        default="mr",
        description="Target language ('mr' or 'en')",
        json_schema_extra={"example": "mr"}
    )
