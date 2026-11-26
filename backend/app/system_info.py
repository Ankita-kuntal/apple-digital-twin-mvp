"""Proposal-aligned layered architecture metadata for viva / teacher demo."""
from __future__ import annotations

import json
from pathlib import Path

from app.config import MODELS_DIR
from app.tabular_ml import RF_IRR_PATH, RF_RISK_PATH

LAYERS = [
    {
        "layer": 1,
        "name": "Data acquisition",
        "proposal": "IoT sensors",
        "mvp": "PlantVillage images + public CSV + Open-Meteo weather API (no hardware)",
        "status": "active",
    },
    {
        "layer": 2,
        "name": "Image preprocessing & disease CV",
        "proposal": "CNN, transfer learning, YOLO",
        "mvp": "Resize/normalize pipeline; MobileNet selected in metrics; upload inference",
        "status": "active",
    },
    {
        "layer": 3,
        "name": "Digital twin core",
        "proposal": "PostgreSQL orchard blocks",
        "mvp": "SQLite blocks + diagnosis history",
        "status": "active",
    },
    {
        "layer": 4,
        "name": "Risk & irrigation ML",
        "proposal": "Random Forest vs XGBoost",
        "mvp": "RF trained on weather_soil_training.csv; XGBoost via ml/train_tabular.py",
        "status": "active",
    },
    {
        "layer": 5,
        "name": "What-if simulation",
        "proposal": "Fork twin, change weather/irrigation, re-run models",
        "mvp": "POST /api/what-if with before/after ML scores",
        "status": "active",
    },
    {
        "layer": 6,
        "name": "Delivery",
        "proposal": "React dashboard + SMS/voice",
        "mvp": "Officer dashboard UI + mock farmer alert queue",
        "status": "active",
    },
]


def build_status() -> dict:
    disease_metrics = MODELS_DIR / "disease_model_comparison.json"
    dm = {}
    if disease_metrics.is_file():
        dm = json.loads(disease_metrics.read_text(encoding="utf-8"))
    return {
        "iot_hardware": False,
        "data_sources": [
            "PlantVillage (script: ml/download_plantvillage.py)",
            "data/weather_soil_training.csv",
            "Open-Meteo API (Srinagar)",
            "data/samples/ field & demo leaf images",
        ],
        "persistence": "SQLite data/twin.db",
        "models": {
            "disease_cv": dm.get("models", []),
            "tabular_rf_ready": RF_RISK_PATH.is_file() and RF_IRR_PATH.is_file(),
        },
        "layers": LAYERS,
    }