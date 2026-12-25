"""
Task 5: Model Evaluation
Evaluates YOLO models on the same test dataset
and saves overall and per-class metrics.
"""

from pathlib import Path
import argparse
import csv

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA = ROOT / "data" / "data.yaml"
OUTPUT_DIR = ROOT / "report" / "figures" / "task5_evaluation"


def evaluate(args):
    weights = args.weights.resolve()
    data_yaml = args.data.resolve()

    if not weights.exists():
        raise FileNotFoundError(f"Model weights not found: {weights}")

    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    print("\nLoading model...")
    print(f"Weights: {weights}")
    print(f"Dataset: {data_yaml}")
    print(f"Split: {args.split}")

    model = YOLO(str(weights))

    print("\nStarting evaluation...\n")

    metrics = model.val(
        data=str(data_yaml),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        workers=2,
        plots=True,
        verbose=True,
        project=str(OUTPUT_DIR),
        name=weights.stem,
        exist_ok=False,
    )

    box = metrics.box

    # Overall metrics
    rows = [
        ["all", box.mp, box.mr, box.map50, box.map]
    ]

    # Per-class metrics
    for i, class_id in enumerate(box.ap_class_index):
        class_name = metrics.names[int(class_id)]
        class_metrics = box.class_result(i)

        rows.append([
            class_name,
            *class_metrics
        ])

    # Save CSV
    save_dir = Path(metrics.save_dir)
    csv_path = save_dir / "test_metrics.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "class",
            "precision",
            "recall",
            "mAP50",
            "mAP50-95",
        ])

        for row in rows:
            formatted = [
                row[0],
                *[f"{value * 100:.2f}" for value in row[1:]]
            ]
            writer.writerow(formatted)

    # Print results
    print("\n========== EVALUATION RESULTS ==========")

    for row in rows:
        print(f"\nClass: {row[0]}")
        print(f"Precision:  {row[1] * 100:.2f}%")
        print(f"Recall:     {row[2] * 100:.2f}%")
        print(f"mAP50:      {row[3] * 100:.2f}%")
        print(f"mAP50-95:   {row[4] * 100:.2f}%")

    print("\n========================================")
    print(f"CSV saved to: {csv_path}")
    print(f"Plots saved to: {save_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a YOLO model on the test dataset."
    )

    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to the model .pt file",
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to dataset YAML",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["val", "test"],
    )

    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", type=str, default="cpu")

    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()