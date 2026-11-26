"""Weather API layer (Open-Meteo) — replaces physical IoT sensors for this MVP."""
from __future__ import annotations

import logging

import httpx

from app.database import list_blocks, update_block_weather

logger = logging.getLogger(__name__)

# Srinagar, Kashmir (apple belt context)
DEFAULT_LAT = 34.0837
DEFAULT_LON = 74.7973

OPEN_METEO = "https://api.open-meteo.com/v1/forecast"


def fetch_current_weather(lat: float = DEFAULT_LAT, lon: float = DEFAULT_LON) -> dict:
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,precipitation",
        "timezone": "Asia/Kolkata",
    }
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(OPEN_METEO, params=params)
        resp.raise_for_status()
        data = resp.json()
    current = data.get("current", {})
    temp = float(current.get("temperature_2m", 14.0))
    humidity = float(current.get("relative_humidity_2m", 75.0))
    rain = float(current.get("precipitation", 0.0))
    return {
        "temp_c": round(temp, 1),
        "humidity_pct": round(humidity, 1),
        "rain_mm_24h": round(max(rain, 0.0), 1),
        "source": "open-meteo",
        "lat": lat,
        "lon": lon,
    }


def sync_all_blocks(lat: float = DEFAULT_LAT, lon: float = DEFAULT_LON) -> dict:
    """Pull API once; apply to all virtual orchard blocks (slight per-block variation)."""
    base = fetch_current_weather(lat, lon)
    updates = []
    blocks = list_blocks()
    for i, block in enumerate(blocks):
        offset = (i - 1) * 0.3
        temp = base["temp_c"] + offset
        hum = min(99, base["humidity_pct"] + i)
        rain = base["rain_mm_24h"] + (i * 0.5)
        soil = block["soil_moisture_pct"]
        update_block_weather(block["id"], temp, hum, rain, soil)
        updates.append({"block_id": block["id"], "weather": {"temp_c": temp, "humidity_pct": hum, "rain_mm_24h": rain}})
    return {"synced_blocks": len(updates), "base_reading": base, "per_block": updates}