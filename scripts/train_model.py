from pathlib import Path
import shutil
import argparse

from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset


# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_YAML = ROOT / "data" / "data.yaml"
DATASET_DIR = ROOT / "datasets"

MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "report" / "figures"
RUNS_DIR = ROOT / "runs"


# Training settings
MODEL_NAME = "yolov8n.pt"
EPOCHS = 50
IMAGE_SIZE = 640
BATCH_SIZE = 8
PATIENCE = 15


def train_model():

    # Check required files and folders
    if not DATA_YAML.exists():
        raise FileNotFoundError("data.yaml was not found!")

    if not DATASET_DIR.exists():
        raise FileNotFoundError("Dataset folder was not found!")

    # Validate dataset configuration and paths
    print("Checking dataset configuration...")

    check_det_dataset(str(DATA_YAML))

    print("Dataset configuration is valid!")

    # Create output folders
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Protect the existing trained model
    output_model = MODELS_DIR / "baseline_best.pt"

    if output_model.exists():
        raise FileExistsError(
            "baseline_best.pt already exists. "
            "The existing model will not be overwritten."
        )

    print("Loading YOLOv8n model...")

    model = YOLO(MODEL_NAME)

    print("Starting a NEW baseline training run...")

    # Train the model
    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        pretrained=True,
        project=str(RUNS_DIR),
        name="baseline_training",
        save=True,
        save_period=5,
        plots=True,
        patience=PATIENCE,
        workers=2
    )

    # Get training results folder
    save_dir = Path(model.trainer.save_dir)

    # Locate best model weights
    best_weights = save_dir / "weights" / "best.pt"

    if not best_weights.exists():
        raise FileNotFoundError(
            "Best model weights were not found!"
        )

    # Save best model without overwriting an existing model
    shutil.copy2(best_weights, output_model)

    print("Best model saved successfully!")

    # Copy training plots and CSV files
    for file in save_dir.iterdir():

        if file.is_file() and file.suffix.lower() in [".png", ".csv"]:
            shutil.copy2(file, FIGURES_DIR / file.name)

    print("\nTraining completed successfully!")
    print("Model saved in:", output_model)
    print("Results saved in:", FIGURES_DIR)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="YOLOv8n baseline training"
    )

    parser.add_argument(
        "--train",
        action="store_true",
        help="Start a NEW training run"
    )

    args = parser.parse_args()

    if args.train:
        train_model()
    else:
        print("No training was started.")
        print(
            "To start a NEW training run, use:"
        )
        print(
            "python scripts/train_model.py --train"
        )