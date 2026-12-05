from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets" / "data"
FIG_DIR = ROOT / "report" / "figures"
SPLITS = ["train", "val", "test"]

CLASS_NAMES = {0: "class_0", 1: "class_1"}


def read_labels(label_file):
    boxes = []
    text = label_file.read_text().strip()
    if not text:
        return boxes 
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue 
        cls, x, y, w, h = parts
        boxes.append((int(float(cls)), float(x), float(y), float(w), float(h)))
    return boxes


def category(row):
    if row["has_class_0"] and row["has_class_1"]:
        return "both"
    if row["has_class_0"]:
        return f"only {CLASS_NAMES[0]}"
    if row["has_class_1"]:
        return f"only {CLASS_NAMES[1]}"
    return "none (empty label)"


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    image_rows, box_rows = [], []

    for split in SPLITS:
        label_dir = DATA_DIR / split / "labels"
        for label_file in sorted(label_dir.glob("*.txt")):
            boxes = read_labels(label_file)
            classes = {b[0] for b in boxes}
            image_rows.append({
                "split": split,
                "file": label_file.stem,
                "n_boxes": len(boxes),
                "has_class_0": 0 in classes,
                "has_class_1": 1 in classes,
            })
            for cls, x, y, w, h in boxes:
                box_rows.append({"split": split, "class_id": cls,
                                 "w": w, "h": h, "area": w * h})

    images = pd.DataFrame(image_rows)
    boxes = pd.DataFrame(box_rows)
    images["category"] = images.apply(category, axis=1)

    unknown = set(boxes["class_id"]) - set(CLASS_NAMES)
    if unknown:
        print("Warning: Unexpected class ids:", unknown)
    boxes["class_name"] = boxes["class_id"].map(CLASS_NAMES)

    print("\n=== number of images per split ===")
    print(images["split"].value_counts())
    print("\n=== images per category ===")
    print(images["category"].value_counts())
    print("\n=== number of boxes per class ===")
    counts = boxes["class_name"].value_counts()
    print(counts)
    print(f"\nRatio of imbalance (largest class / smallest class): {counts.max() / counts.min():.2f}")
    print("\n=== Box area (percentage of image) ===")
    print(boxes.groupby("class_name")["area"].describe())
    print("\n=== Share of each category (%) ===")
    print((images["category"].value_counts(normalize=True) * 100).round(1))

    print("\n=== Category share inside each split (%) ===")
    print((pd.crosstab(images["split"], images["category"], normalize="index") * 100).round(1))

    small = boxes.groupby("class_name")["area"].apply(lambda s: (s < 0.01).mean() * 100)
    print("\n=== Share of small boxes (< 1% of image area), % ===")
    print(small.round(1))
    
    images.to_csv(FIG_DIR / "image_summary.csv", index=False)

    pd.crosstab(images["category"], images["split"]).plot(kind="bar")
    plt.title("Images per category and split")
    plt.ylabel("Number of images")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "images_per_category.png", dpi=150)
    plt.close()

    pd.crosstab(boxes["class_name"], boxes["split"]).plot(kind="bar")
    plt.title("Bounding boxes per class and split")
    plt.ylabel("Number of boxes")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "boxes_per_class.png", dpi=150)
    plt.close()

    bins = np.logspace(-5, 0, 50)
    for name, group in boxes[boxes["area"] > 0].groupby("class_name"):
        plt.hist(group["area"], bins=bins, alpha=0.6, label=name)
    plt.xscale("log")
    plt.title("Box area distribution (fraction of image)")
    plt.xlabel("Box area / image area")
    plt.ylabel("Number of boxes")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "box_area_distribution.png", dpi=150)
    plt.close()

    print(f"\nGraphics saved to: {FIG_DIR}")


if __name__ == "__main__":
    main()