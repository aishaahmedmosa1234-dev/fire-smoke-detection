"""
Helper functions for inference (Member 6).
Location: app/detection_utils.py
No UI code here, so Member 7 can import these freely.
"""
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def to_rgb_array(image) -> np.ndarray:
    """Convert a path, PIL image, or numpy array into an RGB numpy array."""
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))
    if isinstance(image, np.ndarray):
        if image.ndim == 2:  # grayscale -> 3 channels
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[2] == 4:  # drop alpha channel
            image = image[:, :, :3]
        return image
    raise TypeError(f"Unsupported image type: {type(image)}")


def flip_channels(arr: np.ndarray) -> np.ndarray:
    """RGB <-> BGR (the operation is the same in both directions)."""
    return np.ascontiguousarray(arr[:, :, ::-1])


def parse_detections(result, names) -> list:
    """
    Convert an Ultralytics result into the agreed format:
    {"class": "fire", "confidence": 0.87, "box": [x1, y1, x2, y2]}
    Class names come from the model (model.names), never hardcoded by index.
    """
    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        detections.append({
            "class": names[cls_id],
            "confidence": round(float(box.conf[0]), 4),
            "box": [round(v, 1) for v in box.xyxy[0].tolist()],
        })
    return detections


def summarize_detections(detections: list) -> dict:
    """Simple status for the UI: which classes were found and how many."""
    counts = {}
    for d in detections:
        name = d["class"].lower()
        counts[name] = counts.get(name, 0) + 1

    fire = counts.get("fire", 0) > 0
    smoke = counts.get("smoke", 0) > 0
    if fire and smoke:
        status = "Fire and smoke detected"
    elif fire:
        status = "Fire detected"
    elif smoke:
        status = "Smoke detected"
    else:
        status = "No fire or smoke detected"
    return {"fire": fire, "smoke": smoke, "status": status, "counts": counts}


def list_images(source) -> list:
    """Return a sorted list of image paths from a file or a folder."""
    source = Path(source)
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    return [source]


def extract_detections(result) -> list:
    """
    Return detections in the agreed format:
    [{"class": "fire", "confidence": 0.87, "box": [x1, y1, x2, y2]}]

    Accepts the output of predict() (the tuple annotated_image, detections),
    a plain detections list, or a raw Ultralytics result.
    """
    if isinstance(result, tuple) and len(result) == 2:
        return list(result[1])
    if isinstance(result, list):
        return result
    if hasattr(result, "boxes") and hasattr(result, "names"):
        return parse_detections(result, result.names)
    raise TypeError(f"Unsupported result type: {type(result)}")


def get_detection_summary(detections: list) -> dict:
    """
    Summary used by the UI (app.py):
      total              : number of detected objects
      classes            : sorted list of unique class names found
      highest_confidence : highest confidence as a percentage (0-100)
    """
    if not detections:
        return {"total": 0, "classes": [], "highest_confidence": 0.0}

    classes = sorted({d["class"] for d in detections})
    highest = max(d["confidence"] for d in detections) * 100
    return {
        "total": len(detections),
        "classes": classes,
        "highest_confidence": round(highest, 2),
    }
