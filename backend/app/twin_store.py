"""Digital twin orchestration: DB state + ML risk + what-if simulation."""
from __future__ import annotations

from copy import deepcopy

from app import database as db
from app.tabular_ml import predict_risk_irrigation


def list_blocks() -> list[dict]:
    return db.list_blocks()


def get_block(block_id: str) -> dict | None:
    return db.get_block(block_id)


def attach_diagnosis(
    block_id: str,
    diagnosis: dict,
    filename: str | None = None,
    image_source: str = "upload",
) -> dict | None:
    return db.attach_diagnosis(block_id, diagnosis, filename, image_source)


def block_risk_snapshot(block_id: str) -> dict | None:
    block = get_block(block_id)
    if not block:
        return None
    ml = predict_risk_irrigation(block["weather"], block["soil_moisture_pct"])
    return {"block_id": block_id, "block_name": block["name"], **ml, "farmer_message": farmer_message(ml)}


def what_if(block_id: str, weather_delta: dict | None, irrigation_mm: float | None) -> dict | None:
    base = get_block(block_id)
    if base is None:
        return None
    w = deepcopy(base["weather"])
    if weather_delta:
        w.update(weather_delta)
    moisture = float(base["soil_moisture_pct"])
    if irrigation_mm is not None:
        moisture = min(95.0, moisture + irrigation_mm * 0.8)
    baseline_ml = predict_risk_irrigation(base["weather"], base["soil_moisture_pct"])
    scenario_ml = predict_risk_irrigation(w, moisture)
    return {
        "block_id": block_id,
        "simulation": "copy_twin_state_then_apply_scenario",
        "baseline": {
            "weather": base["weather"],
            "soil_moisture_pct": base["soil_moisture_pct"],
            **baseline_ml,
        },
        "scenario": {
            "weather": w,
            "soil_moisture_pct": round(moisture, 1),
            **scenario_ml,
        },
        "delta_scab_risk": round(
            scenario_ml["disease_risk_scab"] - baseline_ml["disease_risk_scab"],
            3,
        ),
        "farmer_message": farmer_message(scenario_ml),
    }


def farmer_message(ml: dict) -> str:
    risk = ml.get("disease_risk_scab", 0)
    need_water = ml.get("irrigation_recommended", False)
    if risk >= 0.65:
        return "Scab risk high: spray fungicide when leaves are dry. (SMS/voice ready)"
    if need_water:
        return "Soil moisture low: irrigate lightly in 48 hours."
    return "Conditions moderate: check leaves after next rain."