
"""
ERROR ANALYSIS - FIRE & SMOKE DETECTION

Purpose:
    Analyze False Positives (FP) and False Negatives (FN)
    for YOLOv8n and YOLOv8s.

Test conditions:
    1. Original
    2. Low Lighting
    3. Blur
    4. Fog

Matching:
    Confidence threshold = 0.25
    IoU matching threshold = 0.50
"""

import csv
from pathlib import Path

import cv2
from ultralytics import YOLO


# =========================================================
# 1. PATHS AND CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "YOLOv8n": ROOT / "models" / "baseline_best.pt",
    "YOLOv8s": ROOT / "models" / "exp_yolov8s_best.pt"
}

DATASETS = {
    "original": {
        "images": ROOT / "datasets" / "clean" / "test" / "images",
        "labels": ROOT / "datasets" / "clean" / "test" / "labels"
    },
    "low_lighting": {
        "images": ROOT / "datasets" / "robustness" / "low_lighting" / "images",
        "labels": ROOT / "datasets" / "robustness" / "low_lighting" / "labels"
    },
    "blur": {
        "images": ROOT / "datasets" / "robustness" / "blur" / "images",
        "labels": ROOT / "datasets" / "robustness" / "blur" / "labels"
    },
    "fog": {
        "images": ROOT / "datasets" / "robustness" / "fog" / "images",
        "labels": ROOT / "datasets" / "robustness" / "fog" / "labels"
    }
}

CLASS_NAMES = {
    0: "smoke",
    1: "fire"
}

IMAGE_SIZE = 640
BATCH_SIZE = 8
CONFIDENCE_THRESHOLD = 0.25
IOU_MATCH_THRESHOLD = 0.50
DEVICE = "cpu"

OUTPUT_DIR = ROOT / "report" / "figures" / "task5_error_analysis"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


# =========================================================
# 2. VALIDATE INPUT FILES
# =========================================================

def validate_files():

    for model_name, weights_path in MODELS.items():

        if not weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found: {weights_path}"
            )

    for condition, paths in DATASETS.items():

        if not paths["images"].exists():
            raise FileNotFoundError(
                f"Images folder not found: {paths['images']}"
            )

        if not paths["labels"].exists():
            raise FileNotFoundError(
                f"Labels folder not found: {paths['labels']}"
            )

        image_paths = [
            p for p in paths["images"].iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        if not image_paths:
            raise ValueError(
                f"No images found for condition: {condition}"
            )

        for image_path in image_paths:

            label_path = paths["labels"] / f"{image_path.stem}.txt"

            if not label_path.exists():
                raise FileNotFoundError(
                    f"Missing label for {image_path.name} "
                    f"in condition {condition}"
                )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# =========================================================
# 3. LOAD GROUND TRUTH LABELS
# =========================================================

def load_ground_truth(label_path, image_width, image_height):

    ground_truth = []

    with open(label_path, "r", encoding="utf-8") as file:

        for line in file:

            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id = int(float(values[0]))

            if class_id not in CLASS_NAMES:
                continue

            x_center, y_center, width, height = map(
                float, values[1:]
            )

            # Convert normalized YOLO coordinates to pixel coordinates
            x1 = (x_center - width / 2) * image_width
            y1 = (y_center - height / 2) * image_height
            x2 = (x_center + width / 2) * image_width
            y2 = (y_center + height / 2) * image_height

            ground_truth.append({
                "class_id": class_id,
                "box": [x1, y1, x2, y2]
            })

    return ground_truth


# =========================================================
# 4. CALCULATE IoU
# =========================================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection = (
        intersection_width * intersection_height
    )

    area1 = max(0, box1[2] - box1[0]) * max(
        0, box1[3] - box1[1]
    )

    area2 = max(0, box2[2] - box2[0]) * max(
        0, box2[3] - box2[1]
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# =========================================================
# 5. MATCH PREDICTIONS WITH GROUND TRUTH
# =========================================================

def match_detections(ground_truth, predictions):

    candidate_matches = []

    # Only boxes belonging to the same class can match
    for gt_index, gt in enumerate(ground_truth):

        for pred_index, pred in enumerate(predictions):

            if gt["class_id"] != pred["class_id"]:
                continue

            iou = calculate_iou(
                gt["box"],
                pred["box"]
            )

            if iou >= IOU_MATCH_THRESHOLD:

                candidate_matches.append((
                    iou,
                    gt_index,
                    pred_index
                ))

    # Highest IoU matches are selected first
    candidate_matches.sort(
        key=lambda item: item[0],
        reverse=True
    )

    matched_gt = set()
    matched_predictions = set()
    matched_pairs = []

    for iou, gt_index, pred_index in candidate_matches:

        if gt_index in matched_gt:
            continue

        if pred_index in matched_predictions:
            continue

        matched_gt.add(gt_index)
        matched_predictions.add(pred_index)

        matched_pairs.append((
            gt_index,
            pred_index,
            iou
        ))

    false_negatives = [
        index for index in range(len(ground_truth))
        if index not in matched_gt
    ]

    false_positives = [
        index for index in range(len(predictions))
        if index not in matched_predictions
    ]

    return (
        matched_pairs,
        false_positives,
        false_negatives
    )


# =========================================================
# 6. ANALYZE ONE IMAGE
# =========================================================

def analyze_image(
    model,
    image_path,
    label_path,
    model_name,
    condition,
    summary_counts,
    error_rows,
    image_rows
):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Could not read image: {image_path}"
        )

    image_height, image_width = image.shape[:2]

    ground_truth = load_ground_truth(
        label_path,
        image_width,
        image_height
    )

    # Run model prediction
    result = model.predict(
        source=str(image_path),
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        iou=0.45,
        device=DEVICE,
        verbose=False
    )[0]

    predictions = []

    if result.boxes is not None:

        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()

        for box, class_id, confidence in zip(
            boxes, classes, confidences
        ):

            class_id = int(class_id)

            if class_id not in CLASS_NAMES:
                continue

            predictions.append({
                "class_id": class_id,
                "box": box.tolist(),
                "confidence": float(confidence)
            })

    # Match predictions and ground truth
    matched_pairs, false_positives, false_negatives = (
        match_detections(ground_truth, predictions)
    )

    # Count True Positives by class
    for gt_index, pred_index, iou in matched_pairs:

        class_id = ground_truth[gt_index]["class_id"]

        summary_counts[class_id]["TP"] += 1

    # Analyze False Positives
    for pred_index in false_positives:

        pred = predictions[pred_index]
        class_id = pred["class_id"]

        summary_counts[class_id]["FP"] += 1

        error_rows.append({
            "Model": model_name,
            "Condition": condition,
            "Image": image_path.name,
            "Error_Type": "False Positive",
            "Class": CLASS_NAMES[class_id],
            "Confidence": round(pred["confidence"], 4),
            "Best_IoU": ""
        })

    # Analyze False Negatives
    for gt_index in false_negatives:

        gt = ground_truth[gt_index]
        class_id = gt["class_id"]

        summary_counts[class_id]["FN"] += 1

        # Find the best overlap with any prediction of the same class
        same_class_ious = [
            calculate_iou(gt["box"], pred["box"])
            for pred in predictions
            if pred["class_id"] == class_id
        ]

        best_iou = (
            max(same_class_ious)
            if same_class_ious else 0.0
        )

        error_rows.append({
            "Model": model_name,
            "Condition": condition,
            "Image": image_path.name,
            "Error_Type": "False Negative",
            "Class": CLASS_NAMES[class_id],
            "Confidence": "",
            "Best_IoU": round(best_iou, 4)
        })

    # Save per-image summary only if an error occurred
    fp_count = len(false_positives)
    fn_count = len(false_negatives)

    if fp_count > 0 or fn_count > 0:

        image_rows.append({
            "Model": model_name,
            "Condition": condition,
            "Image": image_path.name,
            "False_Positives": fp_count,
            "False_Negatives": fn_count
        })


# =========================================================
# 7. RUN ERROR ANALYSIS
# =========================================================

def run_error_analysis():

    all_error_rows = []
    all_image_rows = []
    all_summary_rows = []

    total_groups = len(MODELS) * len(DATASETS)
    group_number = 0

    for model_name, weights_path in MODELS.items():

        print("\n" + "=" * 60)
        print(f"Loading model: {model_name}")
        print("=" * 60)

        model = YOLO(str(weights_path))

        for condition, paths in DATASETS.items():

            group_number += 1

            print("\n" + "-" * 60)
            print(
                f"Analysis {group_number}/{total_groups}"
            )
            print(f"Model: {model_name}")
            print(f"Condition: {condition}")
            print("-" * 60)

            image_paths = sorted([
                p for p in paths["images"].iterdir()
                if p.is_file()
                and p.suffix.lower() in IMAGE_EXTENSIONS
            ])

            summary_counts = {
                class_id: {
                    "TP": 0,
                    "FP": 0,
                    "FN": 0
                }
                for class_id in CLASS_NAMES
            }

            for index, image_path in enumerate(
                image_paths, start=1
            ):

                label_path = (
                    paths["labels"] / f"{image_path.stem}.txt"
                )

                analyze_image(
                    model,
                    image_path,
                    label_path,
                    model_name,
                    condition,
                    summary_counts,
                    all_error_rows,
                    all_image_rows
                )

                if index % 500 == 0:
                    print(
                        f"Processed {index}/{len(image_paths)} images."
                    )

            # Calculate per-class metrics
            for class_id, counts in summary_counts.items():

                tp = counts["TP"]
                fp = counts["FP"]
                fn = counts["FN"]

                precision = (
                    tp / (tp + fp)
                    if (tp + fp) > 0 else 0.0
                )

                recall = (
                    tp / (tp + fn)
                    if (tp + fn) > 0 else 0.0
                )

                all_summary_rows.append({
                    "Model": model_name,
                    "Condition": condition,
                    "Class": CLASS_NAMES[class_id],
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                    "Precision": round(precision, 4),
                    "Recall": round(recall, 4)
                })

                print(
                    f"{CLASS_NAMES[class_id]}: "
                    f"TP={tp}, FP={fp}, FN={fn}, "
                    f"Precision={precision:.4f}, "
                    f"Recall={recall:.4f}"
                )

    return (
        all_summary_rows,
        all_error_rows,
        all_image_rows
    )


# =========================================================
# 8. SAVE CSV REPORTS
# =========================================================

def save_csv(file_path, rows, fieldnames):

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


def save_results(summary_rows, error_rows, image_rows):

    save_csv(
        OUTPUT_DIR / "error_analysis_summary.csv",
        summary_rows,
        [
            "Model",
            "Condition",
            "Class",
            "TP",
            "FP",
            "FN",
            "Precision",
            "Recall"
        ]
    )

    save_csv(
        OUTPUT_DIR / "error_details.csv",
        error_rows,
        [
            "Model",
            "Condition",
            "Image",
            "Error_Type",
            "Class",
            "Confidence",
            "Best_IoU"
        ]
    )

    save_csv(
        OUTPUT_DIR / "images_with_errors.csv",
        image_rows,
        [
            "Model",
            "Condition",
            "Image",
            "False_Positives",
            "False_Negatives"
        ]
    )

    print("\nCSV reports saved successfully:")
    print(OUTPUT_DIR / "error_analysis_summary.csv")
    print(OUTPUT_DIR / "error_details.csv")
    print(OUTPUT_DIR / "images_with_errors.csv")

if __name__ == "__main__":

    print("=" * 60)
    print("FIRE & SMOKE DETECTION - ERROR ANALYSIS")
    print("=" * 60)

    print(
        f"Confidence threshold: {CONFIDENCE_THRESHOLD}"
    )
    print(
        f"IoU matching threshold: {IOU_MATCH_THRESHOLD}"
    )

    validate_files()

    summary_rows, error_rows, image_rows = (
        run_error_analysis()
    )

    save_results(
        summary_rows,
        error_rows,
        image_rows
    )

    print("\n" + "=" * 60)
    print("ERROR ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 60)
