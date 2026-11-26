"""Disease CV: preprocess + MobileNet if trained; else demo hints for showcase uploads."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from app.config import CLASSES, FILENAME_HINTS, IMAGE_SIZE, MODELS_DIR

_WEIGHTS = MODELS_DIR / "disease_mobilenet.pt"
_torch_model = None


def _demo_from_filename(filename: str | None) -> tuple[str, float]:
    if not filename:
        return "healthy", 0.55
    lower = filename.lower()
    for key, label in FILENAME_HINTS.items():
        if key in lower:
            canonical = label if label in CLASSES else "healthy"
            return canonical, 0.88
    return "scab", 0.62


def _try_load_torch():
    global _torch_model
    if _torch_model is not None:
        return _torch_model
    if not _WEIGHTS.is_file():
        return None
    try:
        import torch
        import torchvision
        from torchvision import transforms

        model = torchvision.models.mobilenet_v2(weights=None)
        model.classifier[1] = torch.nn.Linear(model.last_channel, len(CLASSES))
        state = torch.load(_WEIGHTS, map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        _torch_model = (model, transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]))
        return _torch_model
    except Exception:
        return None


def predict_disease(pixel_batch: np.ndarray, filename: str | None = None) -> dict:
    loaded = _try_load_torch()
    if loaded is not None:
        import torch

        model, tfm = loaded
        arr = pixel_batch[0]
        arr_uint8 = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
        tensor = tfm(arr_uint8).unsqueeze(0)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            idx = int(torch.argmax(probs).item())
        label = CLASSES[idx] if idx < len(CLASSES) else CLASSES[0]
        return {
            "disease_label": label,
            "confidence": round(float(probs[idx]), 3),
            "mode": "mobilenet_transfer",
            "classes": list(CLASSES),
        }

    label, confidence = _demo_from_filename(filename)
    if label not in CLASSES:
        label = re.sub(r"[^a-z_]", "", label.lower())
        if label not in CLASSES:
            label = "healthy"
    return {
        "disease_label": label,
        "confidence": round(confidence, 3),
        "mode": "demo_filename_hint",
        "classes": list(CLASSES),
    }