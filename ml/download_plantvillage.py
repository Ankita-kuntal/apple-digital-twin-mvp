"""Guide + optional Kaggle download for PlantVillage apple classes (data layer)."""
from __future__ import annotations

import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data" / "plantvillage"

APPLE_CLASSES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
]


def main() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    msg = textwrap.dedent(
        f"""
        PlantVillage apple disease folders (copy into {TARGET}):

        {chr(10).join('  - ' + c for c in APPLE_CLASSES)}

        Options:
        1. Kaggle: PlantVillage dataset → copy only Apple___* folders
        2. GitHub mirror of spMohanty/PlantVillage-Dataset

        Then run: python ml/train_disease.py

        For MVP demo without full download, use 3–4 images in data/samples/
        """
    )
    print(msg.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())