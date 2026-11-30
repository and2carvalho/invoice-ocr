"""
Prepare digits-only Tesseract training data from invoice images.

Unlike the previous version, this script:
1. Crops ONLY the digit lines (not the "Consulte pela Chave" header)
2. Ground truth is just the raw digits (no spaces, no text)
3. Generates more samples by trying multiple ROI strategies
4. Uses both keyword-based and scanning-based detection

Usage:
    python scripts/prepare_digits_training.py [--limit N]
"""

import csv
import glob
import os
import sys
import argparse
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_PADDLE_ENGINE = None


def _get_paddle_engine():
    """Lazy-load PaddleOCR engine. Returns None if unavailable."""
    global _PADDLE_ENGINE
    if _PADDLE_ENGINE is False:
        return None
    if _PADDLE_ENGINE is None:
        try:
            from src.core.paddle_ocr_engine import PaddleOCREngine
            engine = PaddleOCREngine()
            if not engine.available:
                _PADDLE_ENGINE = False
                return None
            engine._ensure_loaded()
            _PADDLE_ENGINE = engine
        except Exception:
            _PADDLE_ENGINE = False
            return None
    return _PADDLE_ENGINE


def find_digit_region_by_paddleocr(gray: np.ndarray, expected_key: str) -> np.ndarray | None:
    """
    4th fallback: use PaddleOCR's text detection to find the line whose recognized
    text best matches the expected 44-digit key. PaddleOCR handles thermal-receipt
    photos that defeat Tesseract.

    Scores each detected text region by counting 4-digit substring matches against
    the expected key. Returns the cropped ROI of the best-scoring region.
    """
    engine = _get_paddle_engine()
    if engine is None:
        return None

    try:
        h, w = gray.shape
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            tmp_path = f.name
            cv2.imwrite(tmp_path, gray)

        try:
            results = list(engine._ocr.predict(tmp_path))
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        if not results:
            return None
        res = results[0]
        rec_texts = res.get("rec_texts") or []
        polys = res.get("dt_polys")
        if polys is None or len(rec_texts) == 0:
            return None

        best_score = 0
        best_box = None

        for idx, text in enumerate(rec_texts):
            if idx >= len(polys):
                break
            digits = "".join(c for c in text if c.isdigit())
            if len(digits) < 8:
                continue
            score = sum(1 for i in range(0, 40, 4) if expected_key[i:i+4] in digits)
            if score > best_score:
                best_score = score
                best_box = polys[idx]

        if best_score < 2 or best_box is None:
            return None

        pts = np.asarray(best_box, dtype=np.float32).reshape(-1, 2)
        x_min = max(0, int(pts[:, 0].min()) - 8)
        x_max = min(w, int(pts[:, 0].max()) + 8)
        y_min = max(0, int(pts[:, 1].min()) - 6)
        y_max = min(h, int(pts[:, 1].max()) + 6)

        if x_max - x_min < 50 or y_max - y_min < 8:
            return None

        return gray[y_min:y_max, x_min:x_max]
    except Exception:
        return None


def _pdf_to_grayscale_pages(pdf_path: str) -> list[np.ndarray]:
    """Render each PDF page to a grayscale numpy array via pypdfium2."""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return []

    pages: list[np.ndarray] = []
    try:
        doc = pdfium.PdfDocument(pdf_path)
        for page in doc:
            pil_img = page.render(scale=2.0).to_pil().convert("L")
            arr = np.asarray(pil_img, dtype=np.uint8)
            pages.append(arr)
        doc.close()
    except Exception:
        return []
    return pages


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


def find_digit_region(gray: np.ndarray, expected_key: str) -> np.ndarray | None:
    """
    Find the region containing ONLY the access key digits.
    Searches for the keyword 'chave'/'acesso' and crops just below it.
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
                wh = data["height"][i]
                if keyword_y is None or y > keyword_y:
                    keyword_y = y
                    keyword_h = wh

        if keyword_y is not None and keyword_h is not None:
            # Digits start ~1.5x text height below keyword, span ~3x height
            digit_top = keyword_y + int(keyword_h * 1.5)
            digit_bottom = min(h, keyword_y + int(keyword_h * 5))
            roi = gray[digit_top:digit_bottom, int(w * 0.05):int(w * 0.95)]
            if roi.shape[0] > 10 and roi.shape[1] > 50:
                return roi
    except Exception:
        pass
    return None


def find_digit_region_by_scan(gray: np.ndarray, expected_key: str) -> np.ndarray | None:
    """
    Scan the image looking for the strip with highest digit density
    matching the expected key. Searches entire image height.
    """
    try:
        import pytesseract

        h, w = gray.shape
        best_roi = None
        best_score = 0

        # Scan from 20% to 90% of image height (wider range)
        for y_pct in range(20, 90, 2):
            y_start = int(h * y_pct / 100)
            y_end = int(h * (y_pct + 6) / 100)
            roi = gray[y_start:y_end, int(w * 0.03):int(w * 0.97)]

            if roi.shape[0] < 10:
                continue

            scaled = cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            text = pytesseract.image_to_string(
                scaled, lang="por",
                config="--psm 7 -c tessedit_char_whitelist=0123456789 ",
                timeout=5,
            ).strip()

            digits = "".join(c for c in text if c.isdigit())
            score = sum(1 for i in range(0, 40, 4) if expected_key[i:i+4] in digits)

            if score > best_score:
                best_score = score
                best_roi = roi

        if best_score >= 2:
            return best_roi
    except Exception:
        pass
    return None


def find_digit_region_by_full_ocr(gray: np.ndarray, expected_key: str) -> np.ndarray | None:
    """
    Use full-image OCR to find which line contains the key digits,
    then crop that region.
    """
    try:
        import pytesseract

        h, w = gray.shape
        scaled = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

        data = pytesseract.image_to_data(
            scaled, lang="por", config="--psm 6 --oem 3",
            output_type=pytesseract.Output.DICT, timeout=15,
        )

        # Find lines with high digit content
        line_digits = {}
        for i, text in enumerate(data["text"]):
            if not text:
                continue
            line_num = data["line_num"][i]
            block_num = data["block_num"][i]
            key = (block_num, line_num)
            if key not in line_digits:
                line_digits[key] = {"digits": "", "y_min": 9999, "y_max": 0, "x_min": 9999, "x_max": 0}
            digits = "".join(c for c in text if c.isdigit())
            line_digits[key]["digits"] += digits
            y = data["top"][i] // 2  # back to original scale
            line_h = data["height"][i] // 2
            x = data["left"][i] // 2
            x_w = data["width"][i] // 2
            line_digits[key]["y_min"] = min(line_digits[key]["y_min"], y)
            line_digits[key]["y_max"] = max(line_digits[key]["y_max"], y + line_h)
            line_digits[key]["x_min"] = min(line_digits[key]["x_min"], x)
            line_digits[key]["x_max"] = max(line_digits[key]["x_max"], x + x_w)

        # Score each line
        best_roi = None
        best_score = 0
        for key, info in line_digits.items():
            digits = info["digits"]
            if len(digits) < 8:
                continue
            score = sum(1 for i in range(0, 40, 4) if expected_key[i:i+4] in digits)
            if score > best_score:
                best_score = score
                # Expand ROI vertically
                y_top = max(0, info["y_min"] - 5)
                y_bot = min(h, info["y_max"] + 5)
                best_roi = gray[y_top:y_bot, int(w * 0.03):int(w * 0.97)]

        if best_score >= 2 and best_roi is not None and best_roi.shape[0] > 10:
            return best_roi
    except Exception:
        pass
    return None


def save_training_sample(
    roi: np.ndarray, key: str, sample_id: str, output_dir: str
) -> bool:
    """Save training sample with digits-only ground truth."""
    # Scale up 2x
    scaled = cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # Light CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(scaled)

    tif_path = os.path.join(output_dir, f"{sample_id}.tif")
    gt_path = os.path.join(output_dir, f"{sample_id}.gt.txt")

    if len(key) != 44 or not key.isdigit():
        return False

    cv2.imwrite(tif_path, enhanced)

    with open(gt_path, "w") as f:
        f.write(key)

    return True


def augment_sample(
    roi: np.ndarray, key: str, base_id: str, output_dir: str, aug_index: int
) -> bool:
    """Create augmented version of a sample."""
    h, w = roi.shape[:2]

    if aug_index == 0:
        # Slight rotation
        angle = np.random.uniform(-3, 3)
        M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
        augmented = cv2.warpAffine(roi, M, (w, h), borderValue=255)
    elif aug_index == 1:
        # Gaussian blur
        augmented = cv2.GaussianBlur(roi, (3, 3), 0.8)
    elif aug_index == 2:
        # Brightness shift
        shift = np.random.randint(-30, 30)
        augmented = np.clip(roi.astype(int) + shift, 0, 255).astype(np.uint8)
    elif aug_index == 3:
        # Noise
        noise = np.random.normal(0, 8, roi.shape).astype(np.uint8)
        augmented = cv2.add(roi, noise)
    else:
        return False

    sample_id = f"{base_id}_aug{aug_index}"
    return save_training_sample(augmented, key, sample_id, output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--output-dir", default="training/digits-gt")
    parser.add_argument("--augment", type=int, default=2, help="Augmentations per sample")
    args = parser.parse_args()

    gt = load_ground_truth()
    print(f"Ground truth: {len(gt)} keys")

    os.makedirs(args.output_dir, exist_ok=True)

    image_paths: dict[str, tuple[str, str]] = {}
    for chunk_dir in sorted(glob.glob("csv/chunk_*/notas")):
        for ext in ("jpg", "pdf"):
            for img_path in sorted(glob.glob(f"{chunk_dir}/*.{ext}")):
                img_id = os.path.basename(img_path).rsplit(".", 1)[0]
                if img_id in gt and img_id not in image_paths:
                    image_paths[img_id] = (img_path, ext)

    print(f"Images with GT: {len(image_paths)} "
          f"(jpg={sum(1 for _, e in image_paths.values() if e=='jpg')}, "
          f"pdf={sum(1 for _, e in image_paths.values() if e=='pdf')})")

    generated = 0
    base_count = 0
    strat_counts = {"keyword": 0, "scan": 0, "full_ocr": 0, "paddle": 0}

    for img_id, (img_path, ext) in sorted(image_paths.items()):
        if generated >= args.limit:
            break

        if ext == "pdf":
            pages = _pdf_to_grayscale_pages(img_path)
            if not pages:
                continue
            gray_pages = pages
        else:
            img = cv2.imread(img_path)
            if img is None:
                continue
            gray_pages = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)]

        key = gt[img_id]
        roi = None
        strategy = None
        for gray in gray_pages:
            roi = find_digit_region(gray, key)
            strategy = "keyword" if roi is not None else None
            if roi is None:
                roi = find_digit_region_by_scan(gray, key)
                strategy = "scan" if roi is not None else None
            if roi is None:
                roi = find_digit_region_by_full_ocr(gray, key)
                strategy = "full_ocr" if roi is not None else None
            if roi is None:
                roi = find_digit_region_by_paddleocr(gray, key)
                strategy = "paddle" if roi is not None else None
            if roi is not None:
                break

        if roi is None:
            continue

        strat_counts[strategy] = strat_counts.get(strategy, 0) + 1

        base_id = f"nfe.digits.exp{base_count}"
        if save_training_sample(roi, key, base_id, args.output_dir):
            generated += 1
            base_count += 1

            for aug_i in range(args.augment):
                if generated >= args.limit:
                    break
                if augment_sample(roi, key, base_id, args.output_dir, aug_i):
                    generated += 1

        if base_count % 25 == 0 and base_count > 0:
            print(f"  {base_count} base samples, {generated} total "
                  f"(strategies: {strat_counts})")

    print(f"\nDone: {base_count} base + augmentations = {generated} total samples")
    print(f"Strategy breakdown: {strat_counts}")
    print(f"Output: {args.output_dir}/")


if __name__ == "__main__":
    main()
