"""
Prepare Tesseract fine-tuning data from real invoice images.

This script:
1. Reads ground truth access keys from CSV files
2. For each image with a known key, extracts the text region containing the key
3. Generates .tif + .gt.txt pairs for tesstrain
4. Splits into train/eval sets

Usage:
    python scripts/prepare_training_data.py [--limit N] [--output-dir DIR]
"""

import csv
import glob
import os
import sys
import argparse
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_ground_truth() -> dict[str, str]:
    """Load access keys from all CSV files."""
    gt = {}
    for csv_file in sorted(glob.glob("csv/chunk_*/invoices_*.csv")):
        with open(csv_file) as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                img_id = row.get("invoice_id", "")
                key = row.get("access_key_44", "")
                if img_id and key and len(key) == 44 and key.isdigit():
                    gt[str(img_id)] = key
    return gt


def find_key_region_by_text_search(gray: np.ndarray) -> np.ndarray | None:
    """
    Find the access key text region using Tesseract word detection.
    Looks for 'chave', 'acesso', 'consulte' keywords.
    """
    try:
        import pytesseract

        h, w = gray.shape
        data = pytesseract.image_to_data(
            gray, lang="por", config="--psm 11 --oem 3",
            output_type=pytesseract.Output.DICT, timeout=10,
        )

        keywords = {"chave", "acesso", "consulte"}
        keyword_y = None
        keyword_h = None

        for i, word in enumerate(data["text"]):
            if not word:
                continue
            if word.lower().strip() in keywords:
                y = data["top"][i]
                word_h = data["height"][i]
                if keyword_y is None or y > keyword_y:
                    keyword_y = y
                    keyword_h = word_h

        if keyword_y is not None:
            roi_top = max(0, keyword_y)
            roi_bottom = min(h, keyword_y + keyword_h * 5)
            roi = gray[roi_top:roi_bottom, int(w * 0.02):int(w * 0.98)]
            if roi.shape[0] > 15 and roi.shape[1] > 50:
                return roi
    except Exception:
        pass
    return None


def find_key_region_by_scanning(gray: np.ndarray, expected_key: str) -> np.ndarray | None:
    """
    Scan vertical strips and find where Tesseract reads the most matching digits.
    Uses digits-only whitelist for speed.
    """
    try:
        import pytesseract

        h, w = gray.shape
        best_roi = None
        best_score = 0

        for y_pct in range(35, 65, 2):
            y_start = int(h * y_pct / 100)
            y_end = int(h * (y_pct + 8) / 100)
            roi = gray[y_start:y_end, int(w * 0.02):int(w * 0.98)]

            # Scale up for better OCR
            scaled = cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

            text = pytesseract.image_to_string(
                scaled, lang="por",
                config="--psm 6 -c tessedit_char_whitelist=0123456789",
                timeout=8,
            ).strip()

            digits = "".join(c for c in text if c.isdigit())

            # Score: how many 4-char subsequences of the key are present
            score = 0
            for i in range(0, 40, 4):
                chunk = expected_key[i : i + 4]
                if chunk in digits:
                    score += 1

            if score > best_score:
                best_score = score
                best_roi = roi

        if best_score >= 3:  # At least 3 out of 11 chunks found
            return best_roi
    except Exception:
        pass
    return None


def prepare_training_sample(
    roi: np.ndarray, key: str, sample_id: str, output_dir: str
) -> bool:
    """
    Save a training sample as .tif + .gt.txt for tesstrain.

    The ground truth is the access key formatted as it appears on the receipt:
    two lines of digits separated by spaces every 4 chars.
    """
    # Scale up for better training resolution
    scaled = cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # Apply light preprocessing (same as we'd use in inference)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(scaled)

    # Save as TIFF (Tesseract training format)
    tif_path = os.path.join(output_dir, f"{sample_id}.tif")
    gt_path = os.path.join(output_dir, f"{sample_id}.gt.txt")

    cv2.imwrite(tif_path, enhanced)

    # Ground truth: the formatted key as it appears on the receipt
    # Line 1: first 24 digits (6 groups of 4)
    # Line 2: remaining 20 digits (5 groups of 4)
    line1 = " ".join(key[i : i + 4] for i in range(0, 24, 4))
    line2 = " ".join(key[i : i + 4] for i in range(24, 44, 4))
    gt_text = f"{line1}\n{line2}"

    with open(gt_path, "w") as f:
        f.write(gt_text)

    return True


def main():
    parser = argparse.ArgumentParser(description="Prepare Tesseract training data")
    parser.add_argument("--limit", type=int, default=300, help="Max samples to generate")
    parser.add_argument(
        "--output-dir", default="training/ground-truth",
        help="Output directory for training data",
    )
    parser.add_argument("--method", choices=["keyword", "scan", "both"], default="both")
    args = parser.parse_args()

    gt = load_ground_truth()
    print(f"Ground truth: {len(gt)} keys loaded")

    os.makedirs(args.output_dir, exist_ok=True)

    # Find all images with ground truth
    image_paths = {}
    for chunk_dir in sorted(glob.glob("csv/chunk_*/notas")):
        for img_path in sorted(glob.glob(f"{chunk_dir}/*.jpg")):
            img_id = os.path.basename(img_path).replace(".jpg", "")
            if img_id in gt:
                image_paths[img_id] = img_path

    print(f"Images with ground truth: {len(image_paths)}")

    generated = 0
    skipped = 0
    failed = 0

    for img_id, img_path in sorted(image_paths.items()):
        if generated >= args.limit:
            break

        img = cv2.imread(img_path)
        if img is None:
            failed += 1
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        expected_key = gt[img_id]

        # Try to find the key region
        roi = None

        if args.method in ("keyword", "both"):
            roi = find_key_region_by_text_search(gray)

        if roi is None and args.method in ("scan", "both"):
            roi = find_key_region_by_scanning(gray, expected_key)

        if roi is None:
            skipped += 1
            if skipped <= 5:
                print(f"  skip {img_id}: no key region found")
            continue

        sample_id = f"nfe.thermal.exp{generated}"
        if prepare_training_sample(roi, expected_key, sample_id, args.output_dir):
            generated += 1
            if generated % 50 == 0:
                print(f"  Generated {generated} samples...")

    print(f"\nDone: {generated} samples generated, {skipped} skipped, {failed} failed")
    print(f"Output: {args.output_dir}/")
    print(f"\nNext steps:")
    print(f"  1. Review samples in {args.output_dir}/")
    print(f"  2. Run: make -C /tmp/tesstrain training \\")
    print(f"       MODEL_NAME=nfe \\")
    print(f"       START_MODEL=por \\")
    print(f"       TESSDATA=/opt/homebrew/share/tessdata \\")
    print(f'       GROUND_TRUTH_DIR={os.path.abspath(args.output_dir)}')


if __name__ == "__main__":
    main()
