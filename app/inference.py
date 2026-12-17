
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "baseline_best.pt"


def load_model():
    """Load the trained YOLO model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return YOLO(str(MODEL_PATH))


def predict(model, image, conf=0.25, iou=0.45):
    """Run fire and smoke detection."""

    results = model.predict(
        source=image,
        conf=conf,
        iou=iou,
        verbose=False
    )

    return results[0]
