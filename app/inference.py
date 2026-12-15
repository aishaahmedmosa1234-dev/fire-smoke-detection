"""
Requirement 6: Model Inference and Fire/Smoke Detection (Member 6).
Location: app/inference.py

Function contract (Member 6 -> Member 7), from CONTRACTS.md:
    load_model(weights_path)                       -> model
    predict(model, image, conf=0.25, iou=0.45)     -> (annotated_image, detections)
        image           : PIL.Image or numpy RGB
        annotated_image : numpy RGB
        detections      : [{"class": "fire", "confidence": 0.87, "box": [x1, y1, x2, y2]}]

Run from the PROJECT ROOT:
    python app/inference.py --source path/to/image_or_folder --save
"""
import argparse
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

try:  # works when running `python app/inference.py` or `streamlit run app/app.py`
    from detection_utils import (flip_channels, list_images, parse_detections,
                                 summarize_detections, to_rgb_array)
except ImportError:  # works when imported as a package from the project root
    from app.detection_utils import (flip_channels, list_images, parse_detections,
                                     summarize_detections, to_rgb_array)

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "report" / "figures" / "inference_samples"

# Weights priority (see CONTRACTS.md section 5): best.pt is the final model
# after evaluation; baseline_best.pt is the fallback until best.pt exists.
FALLBACK_WEIGHTS = ("best.pt", "baseline_best.pt")


def resolve_weights(weights_path=None):
    """Find the weights file using relative paths only."""
    if weights_path is None:
        for name in FALLBACK_WEIGHTS:
            candidate = ROOT / "models" / name
            if candidate.exists():
                return str(candidate)
        raise FileNotFoundError(
            "No weights found in models/. Download baseline_best.pt from the "
            "project Google Drive and put it in models/."
        )

    p = Path(weights_path)
    if p.exists():
        return str(p)
    if (ROOT / p).exists():
        return str(ROOT / p)
    if p.parent == Path("."):
        # bare name like "yolov8n.pt": Ultralytics downloads it automatically
        return str(p)
    raise FileNotFoundError(f"Weights file not found: {weights_path}")


def load_model(weights_path=None):
    """Load a YOLO model. If weights_path is None, use best.pt then baseline_best.pt."""
    return YOLO(resolve_weights(weights_path))


def predict(model, image, conf: float = 0.25, iou: float = 0.45, imgsz: int = 640):
    """Run detection on one image. See the contract at the top of this file."""
    rgb = to_rgb_array(image)
    # Ultralytics treats numpy arrays as BGR, so flip in and flip back out.
    result = model.predict(flip_channels(rgb), conf=conf, iou=iou,
                           imgsz=imgsz, verbose=False)[0]
    annotated_rgb = flip_channels(result.plot())
    return annotated_rgb, parse_detections(result, model.names)


def main():
    parser = argparse.ArgumentParser(description="Fire/Smoke detection inference")
    parser.add_argument("--source", required=True, help="image file or folder")
    parser.add_argument("--weights", default=None,
                        help="default: models/best.pt, then models/baseline_best.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--save", action="store_true",
                        help="save annotated images to report/figures/inference_samples/")
    args = parser.parse_args()

    model = load_model(args.weights)
    print(f"Classes from model: {model.names}")

    if args.save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in list_images(args.source):
        annotated, detections = predict(model, Image.open(path), args.conf, args.iou)
        summary = summarize_detections(detections)
        print(f"{path.name}: {summary['status']} | {detections}")
        if args.save:
            Image.fromarray(annotated).save(OUTPUT_DIR / path.name)

    if args.save:
        print(f"Saved results to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
