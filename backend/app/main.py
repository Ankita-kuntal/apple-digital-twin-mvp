from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import database as db
from app.predictor import predict_disease
from app.preprocess import preprocess_for_model
from app.system_info import LAYERS, build_status
from app.tabular_ml import compare_tabular_offline, ensure_models_trained
from app import twin_store
from app.weather_service import sync_all_blocks

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    ensure_models_trained()
    yield


app = FastAPI(
    title="Apple Orchard Digital Twin (Full MVP)",
    description="All proposal software layers — no IoT hardware",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if (FRONTEND / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND / "assets"), name="assets")


@app.get("/")
def officer_dashboard():
    index = FRONTEND / "index.html"
    if not index.is_file():
        return {"message": "Dashboard missing; use /docs API", "layers": LAYERS}
    return FileResponse(index)


@app.get("/health")
def health():
    return {"status": "ok", "iot_enabled": False}


@app.get("/api/architecture/layers")
def api_layers():
    return {"layers": LAYERS, "note": "Layer 1 uses datasets + weather API instead of IoT."}


@app.get("/api/system/status")
def api_system_status():
    return build_status()


@app.get("/api/blocks")
def api_blocks():
    return {"blocks": twin_store.list_blocks()}


@app.get("/api/blocks/{block_id}")
def api_block(block_id: str):
    block = twin_store.get_block(block_id)
    if not block:
        raise HTTPException(status_code=404, detail="Unknown block")
    return block


@app.get("/api/blocks/{block_id}/risk")
def api_block_risk(block_id: str):
    snap = twin_store.block_risk_snapshot(block_id)
    if not snap:
        raise HTTPException(status_code=404, detail="Unknown block")
    return snap


@app.post("/api/data/sync-weather")
@app.get("/api/data/sync-weather")
def api_sync_weather():
    try:
        return sync_all_blocks()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Weather API failed: {exc}") from exc


@app.post("/api/predict")
async def api_predict(
    file: UploadFile = File(...),
    block_id: str = Form(default=""),
    image_source: str = Form(default="lab"),
):
    if image_source not in ("lab", "field"):
        raise HTTPException(status_code=400, detail="image_source must be lab or field")
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file (jpeg/png).")
    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image too large (max 10 MB).")
    batch = preprocess_for_model(data)
    result = predict_disease(batch, filename=file.filename)
    result["image_source"] = image_source
    if image_source == "field":
        result["generalization_check"] = True
        result["note"] = "Field upload logged for lab vs field comparison (proposal objective)."
    if block_id.strip():
        twin_store.attach_diagnosis(
            block_id.strip(),
            result,
            filename=file.filename,
            image_source=image_source,
        )
    return result


@app.get("/api/ml/disease-comparison")
def api_disease_comparison():
    from app.config import MODELS_DIR
    import json

    path = MODELS_DIR / "disease_model_comparison.json"
    if not path.is_file():
        return {"models": [], "note": "Add metrics file under models/"}
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/ml/tabular-comparison")
def api_tabular_comparison():
    return compare_tabular_offline()


@app.get("/api/diagnoses/recent")
def api_recent_diagnoses():
    return {"diagnoses": db.list_diagnoses(25)}


class WhatIfBody(BaseModel):
    block_id: str
    weather_delta: Optional[dict] = None
    irrigation_mm: Optional[float] = Field(default=None, ge=0, le=50)


@app.post("/api/what-if")
def api_what_if(body: WhatIfBody):
    scenario = twin_store.what_if(body.block_id, body.weather_delta, body.irrigation_mm)
    if scenario is None:
        raise HTTPException(status_code=404, detail="Unknown block_id")
    return scenario


class FarmerAlertBody(BaseModel):
    block_id: str
    phone: str = Field(min_length=6, max_length=15)
    channel: str = Field(default="sms", pattern="^(sms|voice)$")


@app.post("/api/alerts/farmer")
def api_farmer_alert(body: FarmerAlertBody):
    snap = twin_store.block_risk_snapshot(body.block_id)
    if not snap:
        raise HTTPException(status_code=404, detail="Unknown block")
    message = snap["farmer_message"]
    if body.channel == "voice":
        message = f"Voice call script: {message}"
    return db.save_farmer_alert(body.block_id, body.channel, message, body.phone)


@app.get("/api/alerts/recent")
def api_recent_alerts():
    return {"alerts": db.list_alerts(15)}