"""
PhytoMedic Application Root Entrypoint
======================================
Re-exports the FastAPI app from app.api.app for backwards compatibility
and provides local server launch via `python app.py` or `uvicorn app:app`.
"""

from app.api.app import app, get_predictor, get_validator, get_cotton_predictor, get_soybean_predictor
from app.api.schemas import HealthResponse, PredictionResponse, TTSRequest

__all__ = [
    "app",
    "get_predictor",
    "get_validator",
    "get_cotton_predictor",
    "get_soybean_predictor",
    "HealthResponse",
    "PredictionResponse",
    "TTSRequest"
]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.api.app:app", host="127.0.0.1", port=8000, reload=True)
