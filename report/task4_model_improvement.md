# Task 4: Model Improvement and Experiments (YOLOv8s)

## 1. Objective

The baseline (Task 3) trained **YOLOv8n**, the smallest YOLOv8 variant. The goal of this task is to improve that training experiment, not to build an unrelated model. We kept the data, the split and the training settings identical to the baseline and changed one thing only: the model size, from **YOLOv8n** to **YOLOv8s**. Any difference in the results can therefore be attributed to the model.

## 2. Experiment setup

| Setting | Baseline (YOLOv8n) | Experiment (YOLOv8s) |
|---|---|---|
| Model | `yolov8n.pt` | `yolov8s.pt` |
| Pretrained weights | Yes | Yes |
| Epochs | 50 | 50 (stopped early at epoch 46) |
| Early stopping patience | 15 | 15 |
| Batch size | 8 | 8 |
| Image size | 640 | 640 |
| Seed | 0 | 0 |
| Workers | 2 | 2 |
| Hardware | Colab, then Kaggle | Colab (Tesla T4) |

**Data** (same `data/data.yaml` as the baseline, classes: 0 = smoke, 1 = fire):

| Split | Images |
|---|---:|
| Train (clean 14,122 + augmented 3,828) | 17,950 |
| Validation | 3,099 |
| Test | 4,306 |

**Model size:** YOLOv8s has about 11.1 million parameters (28.6 GFLOPs), which is several times larger than YOLOv8n. The saved weights file is about 22 MB.

**Files delivered**

- `scripts/model_optimization.py`: training and test evaluation script.
- `models/exp_yolov8s_best.pt`: best YOLOv8s weights.
- `report/figures/exp_yolov8s/`: `results.csv`, training curves, confusion matrices, PR and F1 curves, `args.yaml`, and sample predictions.

**Note on the training run:** the Colab session disconnected around epoch 41 because of GPU usage limits. Training was resumed from the saved `last.pt` checkpoint with `resume=True`, so the optimizer state and the epoch counter continued from where they stopped. Training stopped early at epoch 46 because validation performance did not improve for 15 consecutive epochs (patience 15). The saved best.pt is the best epoch reached before stopping.

## 3. Results on the test set (4,306 images)

### Overall

| Metric | YOLOv8n (baseline) | YOLOv8s | Change |
|---|---:|---:|---:|
| Precision | 75.65 | 76.40 | +0.75 |
| Recall | 69.08 | 71.25 | +2.17 |
| mAP@50 | 75.29 | 76.63 | +1.34 |
| mAP@50-95 | 43.18 | 43.81 | +0.63 |

### Per class

| Class | Metric | YOLOv8n (baseline) | YOLOv8s | Change |
|---|---|---:|---:|---:|
| Smoke | Precision | 81.2 | 81.19 | -0.01 |
| Smoke | Recall | 75.3 | 77.28 | +1.98 |
| Smoke | mAP@50 | 81.2 | 82.26 | +1.06 |
| Smoke | mAP@50-95 | 49.7 | 50.24 | +0.54 |
| Fire | Precision | 70.1 | 71.60 | +1.50 |
| Fire | Recall | 62.8 | 65.22 | +2.42 |
| Fire | mAP@50 | 69.4 | 71.00 | +1.60 |
| Fire | mAP@50-95 | 36.6 | 37.38 | +0.78 |

The baseline numbers are the ones reported in the project README (Task 3). Both models were evaluated on the same 4,306 test images.

## 4. Training curves and examples

![Training results](figures/exp_yolov8s/results.svg)

![Confusion matrix](figures/exp_yolov8s/confusion_matrix.svg)

![Precision-Recall curve](figures/exp_yolov8s/BoxPR_curve.svg)

![Sample predictions on validation images](figures/exp_yolov8s/val_batch0_pred.jpg)

## 5. Analysis

- YOLOv8s is better than the baseline on every overall metric, but the gain is modest: about **+1.3 points in mAP@50** and +0.6 in mAP@50-95.
- The largest gain is in **recall** (+2.17 overall). For a fire and smoke warning system this matters, because a missed detection is more costly than a false alarm.
- The **fire** class benefits more than smoke (mAP@50 +1.60 against +1.06, recall +2.42 against +1.98). Fire was the weaker class in the baseline, so the larger model narrows the gap a little.
- **Fire is still the weaker class** (mAP@50 of 71.0 against 82.3 for smoke). This is the main remaining weakness and a good target for future work, for example more fire examples or class-balanced augmentation.
- **Cost:** YOLOv8s is larger and slower than YOLOv8n. If the final application must run on weak hardware or in real time, this trade-off should be weighed. Inference speed was not benchmarked fairly between the two models, because our evaluation ran on CPU.

## 6. Conclusion

Moving from YOLOv8n to YOLOv8s with identical data and settings gives a consistent but small improvement, mostly in recall and in the fire class. YOLOv8s is a good candidate for the final model. The final choice between the available versions is made in Task 5 after evaluation and robustness testing.
