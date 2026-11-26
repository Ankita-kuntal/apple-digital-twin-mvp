"""Standard CV preprocess: load, RGB, resize, normalize to [0, 1]."""
from io import BytesIO

import numpy as np
from PIL import Image

from app.config import IMAGE_SIZE


def load_image_bytes(data: bytes) -> Image.Image:
    img = Image.open(BytesIO(data))
    return img.convert("RGB")


def preprocess_for_model(data: bytes) -> np.ndarray:
    """Returns float32 array shape (1, H, W, 3) in 0..1."""
    img = load_image_bytes(data)
    img = img.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)