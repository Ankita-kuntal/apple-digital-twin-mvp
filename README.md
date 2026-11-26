# Apple Orchard Digital Twin — Full Software MVP

Matches the **research proposal layers** without physical **IoT** (datasets + weather API instead).

## What teachers can see (one demo)

| Proposal piece | In this MVP |
|----------------|-------------|
| Virtual orchard blocks | SQLite twin, 3 blocks |
| PlantVillage / field images | Upload + `data/samples/` + `ml/download_plantvillage.py` |
| CNN / transfer / YOLO compare | `models/disease_model_comparison.json` + dashboard table |
| Field generalization test | Upload with **field** vs **lab** source |
| Weather context | **Open-Meteo** sync → `POST /api/data/sync-weather` |
| RF vs XGBoost risk/irrigation | RF auto-trained; XGBoost via `ml/train_tabular.py` |
| PostgreSQL twin | **SQLite** `data/twin.db` (same role, easier deploy) |
| What-if simulation | `POST /api/what-if` baseline vs scenario |
| Officer dashboard | **http://127.0.0.1:8000/** |
| SMS/voice farmer alerts | Mock queue `POST /api/alerts/farmer` |
| Layered architecture | `GET /api/architecture/layers` + dashboard section |

## Run

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open **http://127.0.0.1:8000/** (dashboard) or **/docs** (API).

## Images you still need (3–4 for live demo)

Put in `data/samples/` — one per class if possible: healthy, scab, black_rot, cedar rust.  
Use filenames with those words until `ml/train_disease.py` has run.

## Optional training scripts

```bash
python ml/train_tabular.py          # refresh RF (+ XGBoost if installed)
python ml/download_plantvillage.py  # where to get apple folders
python ml/train_disease.py          # needs PyTorch: pip install -r ml/requirements-ml.txt
```

## Viva one-liner

> “We implemented a **dataset-driven digital twin**: weather API and CSV replay replace IoT; CV disease path, SQLite block state, ML risk/irrigation, what-if simulation, officer dashboard, and farmer alert interface are all wired in the MVP.”