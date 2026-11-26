from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
SAMPLES_DIR = DATA_DIR / "samples"
MODELS_DIR = ROOT / "models"

CLASSES = (
    "healthy",
    "scab",
    "black_rot",
    "cedar_apple_rust",
)

IMAGE_SIZE = (224, 224)

# Demo keywords in filename -> label (showcase until real model exists)
FILENAME_HINTS: dict[str, str] = {
    "healthy": "healthy",
    "scab": "scab",
    "black_rot": "black_rot",
    "blackrot": "black_rot",
    "cedar": "cedar_apple_rust",
    "rust": "cedar_apple_rust",
}