import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets" / "data"
OUT_DIR = ROOT / "datasets" / "subset"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def category(label_file):
    classes = set()
    for line in label_file.read_text().strip().splitlines():
        parts = line.split()
        if parts:
            classes.add(int(float(parts[0])))
    if not classes:
        return "none"
    if classes == {0}:
        return "smoke"
    if classes == {1}:
        return "fire"
    return "both"


def make_subset(split, fraction, seed):
    img_dir = DATA_DIR / split / "images"
    lbl_dir = DATA_DIR / split / "labels"
    groups = defaultdict(list)
    for img in sorted(img_dir.iterdir()):
        if img.suffix.lower() not in IMAGE_EXTS:
            continue
        label = lbl_dir / f"{img.stem}.txt"
        if label.exists():
            groups[category(label)].append((img, label))

    rng = random.Random(seed)
    out_img = OUT_DIR / split / "images"
    out_lbl = OUT_DIR / split / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    summary = {}
    for cat in sorted(groups):
        items = groups[cat]
        k = max(1, round(len(items) * fraction))
        chosen = rng.sample(items, k)
        summary[cat] = (k, len(items))
        for img, label in tqdm(chosen, desc=f"{split}/{cat}", leave=False):
            shutil.copy2(img, out_img / img.name)
            shutil.copy2(label, out_lbl / label.name)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Create a stratified subset of D-Fire")
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    args = parser.parse_args()

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)  

    for split in args.splits:
        summary = make_subset(split, args.fraction, args.seed)
        total_k = sum(k for k, _ in summary.values())
        total_n = sum(n for _, n in summary.values())
        print(f"\n=== {split}: {total_k} of {total_n} images ===")
        for cat, (k, n) in summary.items():
            print(f"  {cat:6s}: {k:5d} / {n:5d}  ({k / total_k * 100:.1f}% of subset)")

    test_path = "subset/test/images" if "test" in args.splits else "data/test/images"
    yaml_path = ROOT / "data" / "data_subset.yaml"
    yaml_path.write_text(
        "# Subset of D-Fire for quick experiments (created by scripts/create_subset.py)\n"
        "# Run all commands from the project root.\n\n"
        "path: datasets\n"
        "train: subset/train/images\n"
        "val: subset/val/images\n"
        f"test: {test_path}\n\n"
        "nc: 2\n"
        "names:\n"
        "  0: smoke\n"
        "  1: fire\n",
        encoding="utf-8",
    )
    print(f"\nSubset saved to: {OUT_DIR}")
    print(f"YAML saved to: {yaml_path}")


if __name__ == "__main__":
    main()