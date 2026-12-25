
"""
ROBUSTNESS TESTING - FIRE & SMOKE DETECTION

Purpose:
    Evaluate YOLO models under different image conditions:
    1. Low Lighting
    2. Blur
    3. Fog

Models:
    - YOLOv8n (Baseline)
    - YOLOv8s (Improved)

Evaluation metrics:
    Precision, Recall, mAP50, mAP50-95
"""

import csv
from pathlib import Path

from ultralytics import YOLO


# =========================================================
# 1. PATHS AND CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "YOLOv8n": ROOT / "models" / "baseline_best.pt",
    "YOLOv8s": ROOT / "models" / "exp_yolov8s_best.pt"
}

CONDITIONS = [
    "low_lighting",
    "blur",
    "fog"
]

OUTPUT_DIR = ROOT / "report" / "figures" / "task5_robustness"

# Same evaluation settings used in the previous evaluation
IMAGE_SIZE = 640
BATCH_SIZE = 8
CONFIDENCE = 0.001
IOU = 0.7
DEVICE = "cpu"


# =========================================================
# 2. VALIDATE INPUT FILES
# =========================================================

def validate_files():

    for model_name, weights_path in MODELS.items():

        if not weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found: {weights_path}"
            )

    for condition in CONDITIONS:

        yaml_path = (
            ROOT / "datasets" / "robustness"
            / condition / "data.yaml"
        )

        if not yaml_path.exists():
            raise FileNotFoundError(
                f"Dataset YAML not found: {yaml_path}"
            )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# =========================================================
# 3. EXTRACT OVERALL METRICS
# =========================================================

def extract_overall_metrics(metrics):

    box_metrics = metrics.box

    return {
        "Precision": round(float(box_metrics.mp), 4),
        "Recall": round(float(box_metrics.mr), 4),
        "mAP50": round(float(box_metrics.map50), 4),
        "mAP50-95": round(float(box_metrics.map), 4)
    }


# =========================================================
# 4. EXTRACT PER-CLASS METRICS
# =========================================================

def extract_class_metrics(model, metrics, model_name, condition):

    box_metrics = metrics.box

    class_names = model.names

    class_rows = []

    for i, class_id in enumerate(box_metrics.ap_class_index):

        class_rows.append({
            "Model": model_name,
            "Condition": condition,
            "Class": class_names[int(class_id)],
            "Precision": round(float(box_metrics.p[i]), 4),
            "Recall": round(float(box_metrics.r[i]), 4),
            "mAP50": round(float(box_metrics.ap50[i]), 4),
            "mAP50-95": round(float(box_metrics.ap[i]), 4)
        })

    return class_rows


# =========================================================
# 5. RUN ROBUSTNESS EVALUATION
# =========================================================

def run_robustness_testing():

    overall_results = []
    class_results = []

    total_experiments = len(MODELS) * len(CONDITIONS)
    experiment_number = 0

    for model_name, weights_path in MODELS.items():

        print("\n" + "=" * 60)
        print(f"Loading model: {model_name}")
        print("=" * 60)

        model = YOLO(str(weights_path))

        for condition in CONDITIONS:

            experiment_number += 1

            print("\n" + "-" * 60)
            print(
                f"Experiment {experiment_number}/{total_experiments}"
            )
            print(f"Model: {model_name}")
            print(f"Condition: {condition}")
            print("-" * 60)

            data_yaml = (
                ROOT / "datasets" / "robustness"
                / condition / "data.yaml"
            )

            # Run validation on the modified test dataset
            metrics = model.val(
                data=str(data_yaml),
                split="test",
                imgsz=IMAGE_SIZE,
                batch=BATCH_SIZE,
                conf=CONFIDENCE,
                iou=IOU,
                device=DEVICE,
                plots=True,
                project=str(OUTPUT_DIR),
                name=f"{model_name}_{condition}",
                exist_ok=True
            )

            # Overall metrics
            overall = extract_overall_metrics(metrics)

            overall_row = {
                "Model": model_name,
                "Condition": condition,
                **overall
            }

            overall_results.append(overall_row)

            # Per-class metrics
            class_rows = extract_class_metrics(
                model,
                metrics,
                model_name,
                condition
            )

            class_results.extend(class_rows)

            print("\nResults:")
            for metric_name, value in overall.items():
                print(f"{metric_name}: {value:.4f}")

    return overall_results, class_results


# =========================================================
# 6. SAVE RESULTS TO CSV
# =========================================================

def save_results(overall_results, class_results):

    overall_path = OUTPUT_DIR / "robustness_summary.csv"

    class_path = OUTPUT_DIR / "robustness_per_class.csv"

    # Save overall results
    with open(
        overall_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "Model",
            "Condition",
            "Precision",
            "Recall",
            "mAP50",
            "mAP50-95"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(overall_results)

    # Save per-class results
    with open(
        class_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "Model",
            "Condition",
            "Class",
            "Precision",
            "Recall",
            "mAP50",
            "mAP50-95"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(class_results)

    print("\nCSV files saved successfully:")
    print(overall_path)
    print(class_path)


# =========================================================
# 7. MAIN
# =========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("FIRE & SMOKE DETECTION - ROBUSTNESS TESTING")
    print("=" * 60)

    validate_files()

    overall_results, class_results = (
        run_robustness_testing()
    )

    save_results(
        overall_results,
        class_results
    )

    print("\n" + "=" * 60)
    print("ROBUSTNESS TESTING COMPLETED SUCCESSFULLY")
    print("=" * 60)
