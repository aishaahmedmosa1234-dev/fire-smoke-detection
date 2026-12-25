# Task 5: Model Evaluation & Robustness Testing

## 1. Introduction

This task evaluates two YOLO models (YOLOv8n and YOLOv8s) for the Fire and Smoke Detection System. The evaluation focuses on overall detection performance, robustness under different environmental conditions, and error analysis.

The dataset contains two classes: Smoke (Class 0) and Fire (Class 1).

## 2. Model Evaluation

Both models were evaluated on the clean test dataset containing 4,306 images and 5,189 object instances.

**Evaluation Settings:**

| Parameter | Value |
|---|---:|
| Image Size | 640 |
| Batch Size | 8 |
| Confidence Threshold | 0.001 |
| NMS IoU Threshold | 0.7 |
| Device | CPU |
| Split | Test |

**Overall Results:**

| Metric | YOLOv8n | YOLOv8s |
|---|---:|---:|
| Precision | 75.65% | 75.91% |
| Recall | 69.08% | 71.39% |
| mAP50 | 75.29% | 76.46% |
| mAP50-95 | 43.18% | 43.78% |

YOLOv8s achieved better results across all overall metrics, with a 2.31 percentage-point improvement in Recall. Both models performed better on Smoke detection than Fire detection.

| Class (mAP50) | YOLOv8n | YOLOv8s |
|---|---:|---:|
| Smoke | 81.21% | 81.96% |
| Fire | 69.38% | 70.97% |

### Confusion Matrix and Precision-Recall Curve

**YOLOv8n**

![YOLOv8n Confusion Matrix](figures/task5_evaluation/baseline_best/confusion_matrix.png)
![YOLOv8n PR Curve](figures/task5_evaluation/baseline_best/BoxPR_curve.png)

**YOLOv8s**

![YOLOv8s Confusion Matrix](figures/task5_evaluation/exp_yolov8s_best/confusion_matrix.png)
![YOLOv8s PR Curve](figures/task5_evaluation/exp_yolov8s_best/BoxPR_curve.png)

## 3. Robustness Testing

To evaluate model robustness, three transformations were applied to copies of the test images:

- **Low Lighting:** Brightness reduced using alpha = 0.55.
- **Blur:** Gaussian Blur with kernel size (5, 5) and sigma = 1.2.
- **Fog:** Synthetic white haze overlay with strength = 0.30.

Each condition contained 4,306 images. Original labels were preserved because the transformations did not change object positions.

**Robustness Results:**

| Model | Condition | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| YOLOv8n | Low Lighting | 76.21% | 67.59% | 74.76% | 42.77% |
| YOLOv8n | Blur | 76.90% | 67.72% | 75.00% | 43.01% |
| YOLOv8n | Fog | 74.93% | 68.13% | 74.24% | 42.09% |
| YOLOv8s | Low Lighting | 75.99% | 70.69% | 76.06% | 43.58% |
| YOLOv8s | Blur | 75.71% | 70.68% | 76.05% | 43.54% |
| YOLOv8s | Fog | 75.51% | 69.50% | 75.60% | 42.58% |

YOLOv8s maintained higher Recall and mAP50 across all tested conditions. Fog caused the largest mAP50 reduction for both models compared with the original test results.
The test sets were generated using `augmentation_on_test_dataset.py`.
The tested degradations are mild, so these results do not guarantee robustness under severe conditions.

*Note: Fog was simulated using image blending and does not represent real-world fog recordings.*

## 4. Error Analysis

Error analysis was performed using:

- Confidence Threshold = 0.25
- IoU Matching Threshold = 0.50

The analysis counted True Positives (TP), False Positives (FP), and False Negatives (FN).

**Aggregate Results:**

| Model | Condition | Total FP | Total FN |
|---|---|---:|---:|
| YOLOv8n | Original | 1,372 | 1,480 |
| YOLOv8n | Low Lighting | 1,149 | 1,636 |
| YOLOv8n | Blur | 1,309 | 1,510 |
| YOLOv8n | Fog | 1,313 | 1,574 |
| YOLOv8s | Original | 1,490 | 1,359 |
| YOLOv8s | Low Lighting | 1,247 | 1,458 |
| YOLOv8s | Blur | 1,348 | 1,429 |
| YOLOv8s | Fog | 1,406 | 1,437 |

YOLOv8s produced fewer False Negatives but more False Positives than YOLOv8n across all conditions. Fire detection also showed more missed detections than Smoke detection.

*Note: Error-analysis thresholds differ from the main evaluation settings, so their Precision and Recall values are not directly comparable.*

## 5. Visualizations

Five comparison charts were generated:

- `map50_comparison.png`![alt text](figures/task5_final/map50_comparison.png)
- `recall_comparison.png`![alt text](figures/task5_final/recall_comparison.png)
- `fp_fn_comparison.png`![alt text](figures/task5_final/fp_fn_comparison.png)
- `smoke_map50_comparison.png`![alt text](figures/task5_final/smoke_map50_comparison.png)
- `fire_map50_comparison.png`![alt text](figures/task5_final/fire_map50_comparison.png)

They are saved in `report/figures/task5_final/`.

## 6. Conclusion

YOLOv8s achieved better overall detection performance and higher Recall than YOLOv8n, including under the tested environmental conditions.

However, it generated more false detections. Fire remained more challenging to detect than Smoke for both models.

Overall, YOLOv8s demonstrated stronger detection performance on the evaluated dataset, while the trade-off between missed detections and false alarms should be considered before deployment.

YOLOv8s is selected as the final model because its higher Recall means fewer missed detections, which is critical in fire alarm systems, at the cost of more false alarms.