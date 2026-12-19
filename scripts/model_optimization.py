"""Member 4: YOLOv8s experiment, using the same settings as the YOLOv8n baseline."""

from pathlib import Path
import argparse
import csv
import shutil

from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "report" / "figures" / "exp_yolov8s"  # keeps baseline figures safe
OUTPUT_MODEL = MODELS_DIR / "exp_yolov8s_best.pt"

# Same as the baseline; only the model changes
MODEL_NAME = "yolov8s.pt"
EPOCHS = 50
IMAGE_SIZE = 640
BATCH_SIZE = 8
PATIENCE = 15
SEED = 0


def train(data_yaml, project_dir):
    check_det_dataset(str(data_yaml))

    model = YOLO(MODEL_NAME)
    model.train(
        data=str(data_yaml),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        patience=PATIENCE,
        seed=SEED,
        pretrained=True,
        project=str(project_dir),
        name="yolov8s_experiment",
        save=True,
        save_period=5,
        plots=True,
        workers=2,
    )
    return Path(model.trainer.save_dir)


def resume(checkpoint):
    model = YOLO(str(checkpoint))
    model.train(resume=True)
    return Path(model.trainer.save_dir)


def save_outputs(save_dir):
    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Best weights not found: {best}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    shutil.copy2(best, OUTPUT_MODEL)
    for file in save_dir.iterdir():
        if file.is_file() and file.suffix.lower() in [".png", ".csv", ".yaml"]:
            shutil.copy2(file, FIGURES_DIR / file.name)


def evaluate(data_yaml, project_dir):
    """Evaluate the best model on the test set and save the numbers."""
    model = YOLO(str(OUTPUT_MODEL))
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        project=str(project_dir),
        name="yolov8s_test",
    )

    box = metrics.box
    rows = [["all", box.mp, box.mr, box.map50, box.map]]
    for i, class_id in enumerate(box.ap_class_index):
        rows.append([metrics.names[int(class_id)], *box.class_result(i)])

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with open(FIGURES_DIR / "test_metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "precision", "recall", "mAP50", "mAP50-95"])
        for row in rows:
            values = [row[0], *[f"{v * 100:.2f}" for v in row[1:]]]
            writer.writerow(values)
            print(values)


def main():
    parser = argparse.ArgumentParser(description="YOLOv8s experiment")
    parser.add_argument("--train", action="store_true", help="start a new run")
    parser.add_argument("--resume", type=Path, help="path to last.pt")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "data.yaml")
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    args = parser.parse_args()

    if not args.train and not args.resume:
        parser.print_help()
        return

    if OUTPUT_MODEL.exists():
        raise FileExistsError(f"{OUTPUT_MODEL} already exists, it will not be overwritten.")

    if args.resume:
        save_dir = resume(args.resume)
    else:
        save_dir = train(args.data, args.project)

    save_outputs(save_dir)
    evaluate(args.data, args.project)


if __name__ == "__main__":
    main()
