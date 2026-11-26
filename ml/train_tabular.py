"""Train Random Forest and optional XGBoost — matches proposal tabular comparison."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "weather_soil_training.csv"
MODELS = ROOT / "models"
FEATURES = ["temp_c", "humidity_pct", "rain_mm_24h", "soil_moisture_pct"]


def load_xy():
    xs, y_risk, y_irr = [], [], []
    with DATA.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            xs.append([float(row[k]) for k in FEATURES])
            y_risk.append(float(row["scab_risk"]))
            y_irr.append(int(row["need_irrigation"]))
    return np.array(xs), np.array(y_risk), np.array(y_irr)


def main() -> int:
    MODELS.mkdir(parents=True, exist_ok=True)
    x, y_risk, y_irr = load_xy()
    reg = RandomForestRegressor(n_estimators=80, random_state=42)
    reg.fit(x, y_risk)
    clf = RandomForestClassifier(n_estimators=80, random_state=42)
    clf.fit(x, y_irr)
    joblib.dump(reg, MODELS / "rf_scab_risk.joblib")
    joblib.dump(clf, MODELS / "rf_irrigation.joblib")
    mae = float(np.mean(np.abs(reg.predict(x) - y_risk)))
    rf_acc = float(clf.score(x, y_irr))

    metrics = {
        "task": "scab_risk_regression_and_irrigation_classification",
        "features": FEATURES,
        "models": [
            {
                "name": "random_forest",
                "scab_risk_mae": round(mae, 3),
                "irrigation_accuracy": round(rf_acc, 3),
                "selected": True,
            }
        ],
    }
    try:
        from xgboost import XGBClassifier, XGBRegressor

        xreg = XGBRegressor(n_estimators=60, max_depth=4, random_state=42)
        xreg.fit(x, y_risk)
        xclf = XGBClassifier(n_estimators=60, max_depth=4, random_state=42)
        xclf.fit(x, y_irr)
        xmae = float(np.mean(np.abs(xreg.predict(x) - y_risk)))
        xacc = float(xclf.score(x, y_irr))
        metrics["models"].append(
            {
                "name": "xgboost",
                "scab_risk_mae": round(xmae, 3),
                "irrigation_accuracy": round(xacc, 3),
                "selected": False,
            }
        )
    except ImportError:
        print("xgboost not installed; RF only", file=sys.stderr)

    (MODELS / "tabular_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())