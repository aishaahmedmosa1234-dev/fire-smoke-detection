# AI-Based Fire and Smoke Detection System

An AI-powered system that uses deep learning and computer vision to detect fire and smoke in images. It identifies fire and smoke, highlights their locations, and provides detection results to help improve early warning and safety.

**Model:** YOLOv8 | **Dataset:** D-Fire | **Interface:** Streamlit

## Team

| # | Name | GitHub | Responsibility |
|---|---|---|---|
| 1 | | | Data Analysis and Quality Checking |
| 2 | | | Data Preprocessing and Augmentation |
| 3 | | | Baseline Model Training |
| 4 | | | Model Improvement and Experiments |
| 5 | | | Model Evaluation and Testing |
| 6 | | | Model Inference and Fire/Smoke Detection |
| 7 | | | User Interface and Project Integration |

## Installation

### Requirements

- Python 3.13.5 (tested development environment).
- pip
- Git

### Clone the Repository

```bash
git clone https://github.com/aishaahmedmosa1234-dev/fire-smoke-detection.git
cd fire-smoke-detection
```

### Create and Activate a Virtual Environment

```bash
python -m venv venv
```

On Windows:

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Make sure `(venv)` appears at the beginning of the terminal line.

## Dataset (D-Fire)

The project uses the D-Fire dataset, containing images of fire and smoke.

1. Download the prepared dataset from the official D-Fire repository or the project Google Drive folder.
2. Extract the dataset into the project root directory.
3. The expected dataset structure is:

```text
datasets/
├── clean/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── val/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
└── augmented/
    └── train/
        ├── images/
        └── labels/
```

4. The dataset configuration is defined in `data/data.yaml`.
5. The dataset is excluded from GitHub using `.gitignore` because of its large size.

To check the dataset files on Windows PowerShell:

```powershell
(Get-ChildItem datasets -Recurse -Include *.jpg,*.jpeg,*.png).Count
(Get-ChildItem datasets -Recurse -Include *.txt).Count
```

The expected counts depend on the dataset version and preprocessing stage.

## Baseline Model Training

The baseline model was trained using **YOLOv8n** with pretrained weights.

### Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Epochs | 50 |
| Batch Size | 8 |
| Image Size | 640 |
| Patience | 15 |
| Workers | 2 |
| Save Period | 5 |
| Pretrained Weights | True |

Training started on **Google Colab** and was continued on **Kaggle** using a saved checkpoint until reaching 50 epochs.

### Training Deliverables

The baseline training files include:

- `scripts/train_model.py` - Training script.
- `models/baseline_best.pt` - Best trained model weights.
- `args.yaml` - Training configuration.
- `report/figures/results.csv` - Training metrics.
- `report/figures/` - Training plots and result figures.

### Test Evaluation

The trained baseline model was evaluated on the independent test dataset containing **4,306 images**.

#### Overall Results

| Metric | Result |
|---|---:|
| Precision | 75.65% |
| Recall | 69.08% |
| mAP@50 | 75.29% |
| mAP@50-95 | 43.18% |

#### Per-Class Results

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| Smoke | 81.2% | 75.3% | 81.2% | 49.7% |
| Fire | 70.1% | 62.8% | 69.4% | 36.6% |

The model achieved better detection results for smoke than fire on the test dataset.

## Large Files (Google Drive)

The dataset, model weights, and training results are stored in Google Drive:

[Google Drive Project Files](https://drive.google.com/drive/folders/1FAVbemyxHqHJCo8Fuaz2kE_DRz8JiCLp?usp=sharing)

## Project Structure

```text
fire-smoke-detection/
├── app/
├── data/
│   ├── data.yaml
│   └── data_colab.yaml
├── models/
│   └── baseline_best.pt
├── notebooks/
├── report/
│   └── figures/
│       ├── results.csv
│       ├── box_loss.png
│       ├── precision_recall.png
│       └── map_results.png
├── scripts/
│   ├── augmentation.py
│   ├── preprocessing.py
│   ├── resize_dataset.py
│   └── train_model.py
├── slides/
├── args.yaml
├── README.md
├── requirements.txt
└── .gitignore
```

For project paths, file names, function interfaces, and Git rules, refer to `CONTRACTS.md` if available.

## Running the Application

Application instructions will be added after the user interface integration is completed.

## Dataset Source

D-Fire Dataset by Gaia.

Official repository:

https://github.com/gaiasd/DFireDataset