"""
PhytoMedic Agronomic Knowledge Base Service
===========================================
Loads and queries disease knowledge, symptoms, and treatment advisories.
"""

import os
import json
from typing import Dict, Any, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

class KnowledgeBaseService:
    """Service to access agronomic disease information and advisories."""
    
    _soybean_db: Optional[Dict[str, Any]] = None

    @classmethod
    def get_soybean_knowledge(cls) -> Dict[str, Any]:
        """Loads and returns the soybean disease knowledge dictionary."""
        if cls._soybean_db is None:
            paths = [
                os.path.join(PROJECT_ROOT, "backend", "knowledge", "soybean_diseases.json"),
                os.path.join(PROJECT_ROOT, "app", "services", "knowledge", "soybean_diseases.json")
            ]
            for p in paths:
                if os.path.exists(p):
                    with open(p, "r", encoding="utf-8") as f:
                        cls._soybean_db = json.load(f)
                    break
        return cls._soybean_db or {}
