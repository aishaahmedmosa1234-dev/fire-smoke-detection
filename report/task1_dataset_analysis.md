# Task 1: Dataset Analysis and Validation

**Dataset:** D-Fire (fire and smoke detection, YOLO format)
**Scripts:** `scripts/dataset_analysis.py`, `scripts/dataset_validation.py`, `scripts/create_subset.py`
**Outputs:** `report/figures/`

## 1. Overview

The D-Fire dataset contains **21,527 images** with YOLO-format bounding box labels for two classes: **smoke (class 0)** and **fire (class 1)**. The dataset is already divided into train, validation and test sets.

| Split | Images | Share |
|---|---|---|
| train | 14,122 | 65.6% |
| val | 3,099 | 14.4% |
| test | 4,306 | 20.0% |

Class order was verified visually: images containing only class 0 show boxes around smoke plumes, and images containing only class 1 show boxes around flames (see `figures/samples_only_class_0.png` and `figures/samples_only_class_1.png`). This matches `data/data.yaml` (`0: smoke`, `1: fire`).

![Samples with only class 0 (smoke)](figures/samples_only_class_0.png)
![Samples with only class 1 (fire)](figures/samples_only_class_1.png)

## 2. Class Distribution

### Images per category

| Category | Images | Share |
|---|---|---|
| No fire or smoke (empty label file) | 9,838 | 45.7% |
| Smoke only | 5,867 | 27.3% |
| Fire and smoke | 4,658 | 21.6% |
| Fire only | 1,164 | 5.4% |

Almost half of the images contain neither fire nor smoke. These are valid negative examples (their label files are empty), and they help the model avoid false alarms. They must be kept in training.

The category proportions are almost identical across the three splits, so the splits are representative of each other:

| Split | Fire and smoke | None | Smoke only | Fire only |
|---|---|---|---|---|
| train | 21.7% | 45.7% | 27.2% | 5.5% |
| val | 22.7% | 44.4% | 27.3% | 5.6% |
| test | 20.8% | 46.6% | 27.5% | 5.1% |

![Images per category and split](figures/images_per_category.png)

### Bounding boxes per class

| Class | Boxes |
|---|---|
| fire | 14,692 |
| smoke | 11,865 |
| **Total** | **26,557** |

At box level the classes are fairly balanced (ratio 1.24). At image level, however, **fire-only images are about 5 times rarer than smoke-only images**, which may make fire-only scenes harder to learn.

![Boxes per class and split](figures/boxes_per_class.png)

## 3. Box Size

Box area is measured as a fraction of the image area.

| Class | Boxes | Mean | Median | 25% | 75% | Boxes under 1% of image |
|---|---|---|---|---|---|---|
| smoke | 11,865 | 0.226 | 0.142 | 0.016 | 0.378 | 20.2% |
| fire | 14,692 | 0.024 | 0.0054 | 0.0017 | 0.018 | **64.4%** |

Smoke usually covers a large part of the image, while **fire boxes are very small**: the median fire box covers about 0.5% of the image and almost two thirds are below 1%. Small objects are harder to detect, especially at low input resolution.

![Box area distribution](figures/box_area_distribution.png)

## 4. Data Validation

`dataset_validation.py` checks every image and label file for:

- unreadable or corrupted images (Pillow integrity check);
- images without labels, and labels without images;
- malformed label lines, unknown class ids, and invalid or out-of-range coordinates;
- exact duplicate images (MD5 hash), within and across splits.

| Check | Result |
|---|---|
| Corrupted images | 0 |
| Images without labels / labels without images | 0 |
| Exact duplicate images | 0 (also none across train/val/test) |
| Flagged label lines | **347 lines in 294 files** (about 1.4% of images, 1.3% of boxes) |

The 347 flagged lines are split as follows: **321** boxes that extend slightly beyond the image border, and **26** lines with invalid coordinates. By split: train 236, val 55, test 56. The full list is in `figures/validation_issues.csv`.

**Decision:** the original data was not modified. Boxes that slightly exceed the border are tolerated by Ultralytics. Lines with out-of-range values are expected to be skipped by the Ultralytics label check (reported as corrupt in the training log); their number is negligible. This should be confirmed in the training log.

Empty label files are not errors: they are negative images.

## 5. Limitations

- The duplicate check finds **exact** copies only. Many images appear to be frames from fixed surveillance cameras (day and night), so **near-duplicate frames of the same scene may exist across splits**. This can make test scores look better than real-world performance, so the final model should also be evaluated on images from outside D-Fire.
- Smoke has no sharp boundary, so smoke boxes are partly subjective.
- Images come from several sources (file prefixes such as `AoF`, `WEB`, `PublicDataset`), with different quality and lighting.

## 6. Recommendations for the Team

1. **Input size:** because most fire boxes are tiny, compare at least two image sizes (for example 640 and a larger one) in the optimization experiments.
2. **Per-class metrics:** report precision, recall and mAP for **fire and smoke separately**, not only the overall value.
3. **Keep the empty-label images** in training; they act as negative examples.
4. **Quick experiments:** use the 25% subset (below). Run the final training and evaluation on the full dataset and the full test set.
5. **Training log:** check for "ignoring corrupt image/label" warnings and compare with the 26 invalid lines found here.
6. **External test images:** evaluate on images collected outside D-Fire to detect over-optimistic results.

## 7. Quick-Experiment Subset

`scripts/create_subset.py` creates a stratified subset in `datasets/subset/` (ignored by Git) and writes `data/data_subset.yaml`. It keeps **25%** of train and val with the same category proportions (seed 42). The **test set stays full**.

| Split | Subset images | Of | Fire and smoke | None | Smoke only | Fire only |
|---|---|---|---|---|---|---|
| train | 3,529 | 14,122 | 764 | 1,614 | 959 | 192 |
| val | 775 | 3,099 | 176 | 344 | 211 | 44 |

## 8. How to Reproduce

Run from the project root with the virtual environment active:

```
python scripts/dataset_analysis.py
python scripts/dataset_validation.py
python scripts/create_subset.py
```

The dataset must be extracted to `datasets/data/{train,val,test}/{images,labels}`.

## 9. Source

D-Fire dataset by Gaia, solutions on demand. See the official page for citation details: https://github.com/gaiasd/DFireDataset