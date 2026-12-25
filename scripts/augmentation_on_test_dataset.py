
"""
AUGMENTATION ON TEST DATASET
Purpose:
    Generate three robustness test datasets:
    1. Low Lighting
    2. Blur
    3. Fog

Source:
    datasets/clean/test

Output:
    datasets/robustness/
"""

import cv2
import csv
import shutil
import argparse
import numpy as np

from pathlib import Path


# =========================================================
# 1. PATHS AND SETTINGS
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

SOURCE_DIR = ROOT / "datasets" / "clean" / "test"
SOURCE_IMAGES = SOURCE_DIR / "images"
SOURCE_LABELS = SOURCE_DIR / "labels"

OUTPUT_ROOT = ROOT / "datasets" / "robustness"

# Image transformation settings
BRIGHTNESS_FACTOR = 0.55

BLUR_KERNEL_SIZE = (5, 5)
BLUR_SIGMA = 1.2

FOG_STRENGTH = 0.30

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


# =========================================================
# 2. IMAGE AUGMENTATION FUNCTIONS
# =========================================================

def apply_low_lighting(image):
    """
    Reduce image brightness to simulate low-light conditions.
    """
    return cv2.convertScaleAbs(
        image,
        alpha=BRIGHTNESS_FACTOR,
        beta=0
    )


def apply_blur(image):
    """
    Apply Gaussian Blur to simulate blurry images.
    """
    return cv2.GaussianBlur(
        image,
        BLUR_KERNEL_SIZE,
        sigmaX=BLUR_SIGMA
    )


def apply_fog(image):
    """
    Add a white haze overlay to simulate foggy conditions.
    """
    white_overlay = np.full_like(image, 255)

    foggy_image = cv2.addWeighted(
        image,
        1 - FOG_STRENGTH,
        white_overlay,
        FOG_STRENGTH,
        0
    )

    return foggy_image


# =========================================================
# 3. CREATE OUTPUT FOLDERS
# =========================================================

def create_output_folders():

    conditions = [
        "low_lighting",
        "blur",
        "fog"
    ]

    for condition in conditions:

        condition_dir = OUTPUT_ROOT / condition

        (condition_dir / "images").mkdir(
            parents=True,
            exist_ok=True
        )

        (condition_dir / "labels").mkdir(
            parents=True,
            exist_ok=True
        )

        # Create a YOLO dataset configuration file
        yaml_content = f"""path: "{condition_dir.as_posix()}"
train: images
val: images
test: images

nc: 2
names:
  0: smoke
  1: fire
"""

        yaml_path = condition_dir / "data.yaml"

        yaml_path.write_text(
            yaml_content,
            encoding="utf-8"
        )


# =========================================================
# 4. PROCESS TEST IMAGES
# =========================================================

def process_dataset():

    if not SOURCE_IMAGES.exists():
        raise FileNotFoundError(
            f"Test images folder not found: {SOURCE_IMAGES}"
        )

    if not SOURCE_LABELS.exists():
        raise FileNotFoundError(
            f"Test labels folder not found: {SOURCE_LABELS}"
        )

    image_paths = sorted(
        path for path in SOURCE_IMAGES.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        raise ValueError("No test images were found.")

    # Validate labels and images before creating the output
    for image_path in image_paths:

        label_path = SOURCE_LABELS / f"{image_path.stem}.txt"

        if not label_path.exists():
            raise FileNotFoundError(
                f"Missing label for image: {image_path.name}"
            )

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                f"Could not read image: {image_path.name}"
            )

    print(f"Found {len(image_paths)} test images.")
    print("Starting robustness dataset generation...")

    create_output_folders()

    conditions = {
        "low_lighting": apply_low_lighting,
        "blur": apply_blur,
        "fog": apply_fog
    }

    manifest_rows = []

    for index, image_path in enumerate(image_paths, start=1):

        image = cv2.imread(str(image_path))

        label_path = SOURCE_LABELS / f"{image_path.stem}.txt"

        for condition, augmentation_function in conditions.items():

            condition_dir = OUTPUT_ROOT / condition

            output_image = (
                condition_dir / "images" / image_path.name
            )

            output_label = (
                condition_dir / "labels" / label_path.name
            )

            # Apply the selected image transformation
            modified_image = augmentation_function(image)

            # Save modified image
            success = cv2.imwrite(
                str(output_image),
                modified_image
            )

            if not success:
                raise RuntimeError(
                    f"Could not save: {output_image}"
                )

            # Copy the original YOLO label
            shutil.copy2(
                label_path,
                output_label
            )

            manifest_rows.append({
                "original_image": image_path.name,
                "condition": condition,
                "modified_image": str(output_image.relative_to(ROOT)),
                "label_file": str(output_label.relative_to(ROOT))
            })

        if index % 500 == 0:
            print(f"Processed {index}/{len(image_paths)} images.")

    # =====================================================
    # 5. SAVE MANIFEST
    # =====================================================

    manifest_path = OUTPUT_ROOT / "manifest.csv"

    with open(
        manifest_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        fieldnames = [
            "original_image",
            "condition",
            "modified_image",
            "label_file"
        ]

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(manifest_rows)

    # =====================================================
    # 6. FINAL SUMMARY
    # =====================================================

    print("\n" + "=" * 50)
    print("ROBUSTNESS DATASET GENERATION COMPLETED")
    print("=" * 50)

    print(f"Original test images: {len(image_paths)}")
    print(f"Low Lighting images: {len(image_paths)}")
    print(f"Blur images: {len(image_paths)}")
    print(f"Fog images: {len(image_paths)}")

    print(f"Total modified images: {len(manifest_rows)}")

    print(f"\nOutput directory: {OUTPUT_ROOT}")
    print(f"Manifest file: {manifest_path}")


# =========================================================
# 7. MAIN
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Generate robustness test datasets."
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the existing robustness folder before generation."
    )

    args = parser.parse_args()

    if OUTPUT_ROOT.exists():

        if not args.overwrite:
            raise FileExistsError(
                f"\nOutput folder already exists: {OUTPUT_ROOT}\n"
                "If you want to regenerate it, run with --overwrite."
            )

        shutil.rmtree(OUTPUT_ROOT)
        print("Existing robustness folder removed.")

    process_dataset()
