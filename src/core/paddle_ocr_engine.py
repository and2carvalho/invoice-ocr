"""
PaddleOCR engine for access key extraction.

Uses PaddleOCR as a high-accuracy fallback when QR and Tesseract fail.
PaddleOCR is slower (~70s/image on CPU) but significantly more accurate
for reading text from challenging invoice images (blur, perspective, low contrast).

Memory note: PaddleOCR loads ~1.5GB of models. Use lazy initialization
and explicit cleanup when running on memory-constrained systems.
"""

import os
import re
import time

import numpy as np
import structlog

from ..extraction.access_key import AccessKeyExtractor
from ..extraction.validator import validate_access_key
from ..preprocessing.paddle_preproc import deskew_for_paddle

_DESKEW_ENABLED = os.environ.get("PADDLE_DESKEW", "1") not in ("0", "false", "False", "")

logger = structlog.get_logger()


class PaddleOCREngine:
    """
    PaddleOCR-based access key extractor.

    Lazy-loads PaddleOCR models on first use to avoid consuming
    1.5GB of RAM when not needed.
    """

    def __init__(self, timeout: int = 120):
        """
        Args:
            timeout: Max seconds for PaddleOCR processing per image
        """
        self._ocr = None
        self._ocr_server = None
        self._available = None
        self.timeout = timeout
        self.extractor = AccessKeyExtractor()

    @property
    def available(self) -> bool:
        """Check if PaddleOCR is installed."""
        if self._available is None:
            try:
                import paddleocr  # noqa: F401
                self._available = True
            except ImportError:
                self._available = False
                logger.info("PaddleOCR not available")
        return self._available

    def _ensure_loaded(self):
        """Lazy-load PaddleOCR models."""
        if self._ocr is not None:
            return

        if not self.available:
            raise RuntimeError("PaddleOCR not installed")

        from paddleocr import PaddleOCR

        logger.info("Loading PaddleOCR models (mobile)...")
        self._ocr = PaddleOCR(
            use_textline_orientation=True,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="latin_PP-OCRv5_mobile_rec",
            lang="pt",
        )
        logger.info("PaddleOCR loaded (mobile det + rec)")

    def _ensure_server_loaded(self):
        """Load server detection model (heavier but more accurate)."""
        if self._ocr_server is not None:
            return

        # Unload mobile first to save memory
        if self._ocr is not None:
            del self._ocr
            self._ocr = None
            import gc
            gc.collect()

        from paddleocr import PaddleOCR

        logger.info("Loading PaddleOCR models (server det, for retry)...")
        self._ocr_server = PaddleOCR(
            use_textline_orientation=True,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            text_detection_model_name="PP-OCRv5_server_det",
            text_recognition_model_name="latin_PP-OCRv5_mobile_rec",
            lang="pt",
        )
        logger.info("PaddleOCR server loaded")

    def cleanup(self):
        """Release PaddleOCR models from memory."""
        import gc
        if self._ocr is not None:
            del self._ocr
            self._ocr = None
        if self._ocr_server is not None:
            del self._ocr_server
            self._ocr_server = None
        gc.collect()
        logger.info("PaddleOCR unloaded from memory")

    def extract(self, image: np.ndarray) -> dict:
        """
        Extract access key from image using PaddleOCR.

        Args:
            image: Input image as numpy array (BGR format)

        Returns:
            dict with keys:
                success: bool
                key: str | None (44-digit access key)
                confidence: float
                checksum_valid: bool
                time_ms: int
                lines_found: int
                method: str
        """
        if not self.available:
            return self._empty_result(0, error="PaddleOCR not available")

        self._ensure_loaded()

        t0 = time.time()

        try:
            import os
            import tempfile

            import cv2

            # B1.E1: aggressive deskew before predict() — Hough-based.
            # PaddleOCR text detection fragments the 44-digit key when the
            # image is skewed >2deg; correcting first reduces fragmentation.
            if _DESKEW_ENABLED:
                image_for_predict, applied_angle = deskew_for_paddle(image)
                if applied_angle != 0.0:
                    logger.debug("PaddleOCR deskew applied", angle=round(applied_angle, 2))
            else:
                image_for_predict = image

            # Save to temp file (PaddleOCR works better with file paths)
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
                tmp_path = f.name
                cv2.imwrite(tmp_path, image_for_predict)

            results = list(self._ocr.predict(tmp_path))

            elapsed_ms = int((time.time() - t0) * 1000)

            if not results:
                return self._empty_result(elapsed_ms)

            res = results[0]
            rec_texts = res.get("rec_texts", [])
            rec_scores = res.get("rec_scores", [])

            if not rec_texts:
                return self._empty_result(elapsed_ms)

            # Strategy 1: Extract from full concatenated text
            full_text = " ".join(rec_texts)
            result = self.extractor.extract(full_text)
            key = result.key if result.success else None

            # Strategy 2: Concatenate digit-heavy lines
            if not key:
                digit_text = ""
                for text in rec_texts:
                    digits_only = re.sub(r"[^0-9]", "", text)
                    if len(digits_only) >= 4:
                        digit_text += " " + digits_only
                if digit_text:
                    result2 = self.extractor.extract(digit_text)
                    key = result2.key if result2.success else None

            # Strategy 3: Look for lines with 44+ digits pattern
            if not key:
                for text in rec_texts:
                    digits = re.sub(r"[^0-9 ]", "", text).strip()
                    clean = digits.replace(" ", "")
                    if len(clean) >= 44:
                        r = self.extractor.extract(text)
                        if r.success:
                            key = r.key
                            break

            # Strategy 4: Combine adjacent lines with high digit content
            # PaddleOCR sometimes splits the 44-digit key across 2 lines
            if not key:
                for i in range(len(rec_texts) - 1):
                    d1 = re.sub(r"[^0-9]", "", rec_texts[i])
                    d2 = re.sub(r"[^0-9]", "", rec_texts[i + 1])
                    if len(d1) >= 8 and len(d2) >= 4 and 40 <= len(d1) + len(d2) <= 50:
                        combined = d1 + d2
                        r = self.extractor.extract(combined)
                        if r.success and r.key:
                            v = validate_access_key(r.key)
                            if v.is_valid:
                                key = r.key
                                break

            # Strategy 5: Find lines with 38-43 digits (truncated key)
            # and try to complete from adjacent lines
            if not key:
                for i, text in enumerate(rec_texts):
                    digits = re.sub(r"[^0-9]", "", text)
                    if 38 <= len(digits) <= 43:
                        # Try prepending/appending digits from neighbors
                        for j in [i - 1, i + 1]:
                            if 0 <= j < len(rec_texts):
                                neighbor = re.sub(r"[^0-9]", "", rec_texts[j])
                                for combo in [digits + neighbor, neighbor + digits]:
                                    if len(combo) >= 44:
                                        r = self.extractor.extract(combo[:50])
                                        if r.success and r.key:
                                            v = validate_access_key(r.key)
                                            if v.is_valid:
                                                key = r.key
                                                break
                            if key:
                                break
                    if key:
                        break

            # Strategy 6a (B1'): poly-based ROI — locate the digit-densest line
            # in this very predict's rec_polys, crop tight, re-run paddle. Avoids
            # Tesseract PSM 11 keyword search which fails on most failure cases.
            rec_polys = res.get("rec_polys")
            if rec_polys is None:
                rec_polys = res.get("dt_polys")
            if not key and rec_polys is not None and len(rec_polys) == len(rec_texts):
                key = self._try_roi_from_polys(image_for_predict, rec_texts, rec_polys)

            # Strategy 6b: legacy keyword-based ROI (kept as last resort)
            # Use ORIGINAL image (not deskewed) — Tesseract PSM 11 keyword search
            # is robust to small rotations but fails on aggressive deskew (>5°)
            # because the keyword text gets pushed off the expected baseline.
            if not key:
                key = self._try_roi_crop(image, tmp_path)

            # B6.E8: server_det on the ROI crop (not the full image). When the
            # keyword-based ROI is detectable but mobile_det missed the key
            # (287545, 279735 in B4), running server_det on the cropped region
            # is ~5s instead of ~80s for full-image server retry, AND benefits
            # from less competing text. Pass the DESKEWED image — ROI detector
            # uses Tesseract PSM 11 keyword search which fails on >2° skew.
            if not key:
                key = self._try_roi_with_server(image_for_predict)

            # If mobile_det + ROI + server-on-ROI didn't find a key, retry with
            # server_det on the FULL image. DUAL-retry: original first (avoids
            # warpAffine artefacts that confuse server_det on 306827 9° skew),
            # then deskewed when needed (281539 -1.1° gains the missing leading
            # digit only after rotation). Whichever validates first wins. Skip
            # the deskewed pass when no rotation was applied.
            if not key:
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
                    server_path = f.name
                    cv2.imwrite(server_path, image)
                try:
                    key = self._retry_with_server(server_path)
                finally:
                    try:
                        os.unlink(server_path)
                    except Exception:
                        pass
                if not key and image_for_predict is not image:
                    # tmp_path already holds the deskewed image
                    key = self._retry_with_server(tmp_path)
                elapsed_ms = int((time.time() - t0) * 1000)

            # Cleanup temp file
            os.unlink(tmp_path)

            if not key:
                return self._empty_result(elapsed_ms, lines=len(rec_texts))

            # Validate
            validation = validate_access_key(key)
            avg_score = sum(rec_scores) / len(rec_scores) if rec_scores else 0.0

            return {
                "success": validation.is_valid,
                "key": key,
                "confidence": avg_score,
                "checksum_valid": validation.is_valid,
                "time_ms": elapsed_ms,
                "lines_found": len(rec_texts),
                "method": "paddle_ocr",
                "uf": getattr(validation.components, "uf", None) if validation.components else None,
                "uf_name": getattr(validation.components, "uf_name", None) if validation.components else None,
                "model": getattr(validation.components, "model", None) if validation.components else None,
                "cnpj": getattr(validation.components, "cnpj", None) if validation.components else None,
            }

        except Exception as e:
            elapsed_ms = int((time.time() - t0) * 1000)
            logger.error("PaddleOCR extraction failed", error=str(e))
            # Cleanup temp file on error
            try:
                import os
                os.unlink(tmp_path)
            except Exception:
                pass
            return self._empty_result(elapsed_ms, error=str(e))

    @staticmethod
    def _best_hamming_44(cand: str, anchor: str) -> int:
        """Min Hamming distance comparing cand (44 chars) against any 44-window in anchor."""
        if len(anchor) < 44:
            # Pad anchor: align cand to anchor head and tail, count digit mismatches
            n = min(len(cand), len(anchor))
            return sum(1 for i in range(n) if cand[i] != anchor[i]) + (44 - n)
        best = 44
        for s in range(0, len(anchor) - 43):
            window = anchor[s:s + 44]
            d = sum(1 for i in range(44) if cand[i] != window[i])
            if d < best:
                best = d
                if best == 0:
                    break
        return best

    def _try_roi_from_polys(self, image: np.ndarray, rec_texts: list[str], rec_polys) -> str | None:
        """B1': Crop the digit-densest line via paddle's own rec_polys + re-predict.

        Tight crop with 3x upscale, then re-run paddle predict on the crop. Often
        yields a cleaner read than the full-image predict because the recognizer
        is no longer competing with surrounding fragmented text. Apply the same
        extraction strategies on the new lines.
        (Tesseract+nfe in the crop tested 2026-04-29: anchor-gating rejected all
        FPs but it never produces a TP either — reverted.)
        """
        try:
            import os
            import tempfile

            import cv2
            import numpy as np

            polys_arr = np.asarray(rec_polys)

            candidates: list[tuple[int, int]] = []
            for i, t in enumerate(rec_texts):
                d = len(re.sub(r"[^0-9]", "", t))
                if d >= 30:
                    candidates.append((d, i))
            if not candidates:
                return None
            candidates.sort(reverse=True)

            h, w = image.shape[:2]
            for digit_count, idx in candidates[:3]:
                poly = np.asarray(polys_arr[idx])
                if poly.ndim != 2 or poly.shape[1] != 2:
                    continue

                xs, ys = poly[:, 0], poly[:, 1]
                x0 = max(0, int(xs.min()) - 30)
                x1 = min(w, int(xs.max()) + 30)
                line_h = int(ys.max() - ys.min())
                pad_y = max(20, line_h)
                y0 = max(0, int(ys.min()) - pad_y)
                y1 = min(h, int(ys.max()) + pad_y)
                if x1 - x0 < 50 or y1 - y0 < 20:
                    continue

                crop = image[y0:y1, x0:x1]
                scaled = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
                    crop_path = f.name
                    cv2.imwrite(crop_path, scaled)
                try:
                    results = list(self._ocr.predict(crop_path))
                    if not results:
                        continue
                    crop_texts = results[0].get("rec_texts", []) or []
                    if not crop_texts:
                        continue
                    logger.debug(
                        "B1' poly-ROI re-predict",
                        idx=idx,
                        digits=digit_count,
                        crop_lines=len(crop_texts),
                    )
                    found = self._extract_key_from_texts(crop_texts)
                    if found:
                        return found
                finally:
                    try:
                        os.unlink(crop_path)
                    except Exception:
                        pass
            return None
        except Exception as e:
            logger.debug("B1' poly-ROI failed", error=str(e))
            return None

    def _try_roi_crop(self, image: np.ndarray, tmp_path: str) -> str | None:
        """
        Crop the access key region and re-run PaddleOCR on just that area.
        When PaddleOCR reads the full image, it may fragment the key across lines.
        A tight crop forces it to read the key as a single line.
        """
        try:
            import os
            import tempfile

            import cv2

            from .roi_detector import ROIDetector

            detector = ROIDetector(timeout=8)
            roi = detector.detect_access_key_region(image)
            if roi is None:
                return None

            # Enhance the ROI for better OCR
            if len(roi.shape) == 2:
                roi_color = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
            else:
                roi_color = roi

            # Scale up 2x for better digit recognition
            # (B1.E2 4x tested 2026-04-29: zero gain over 2x, +18% latency — reverted)
            # (B1.E3 fastNlMeansDenoisingColored tested 2026-04-29: zero gain, +5% latency — reverted)
            # (B1.E4 CLAHE on Y channel tested 2026-04-29: zero gain — reverted)
            scaled = cv2.resize(roi_color, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

            # Save ROI to temp file
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
                roi_path = f.name
                cv2.imwrite(roi_path, scaled)

            try:
                results = list(self._ocr.predict(roi_path))
                if not results:
                    return None
                rec_texts = results[0].get("rec_texts", [])
                if not rec_texts:
                    return None

                logger.debug("ROI crop PaddleOCR", lines=len(rec_texts),
                             texts=[t for t in rec_texts if len(re.sub(r"[^0-9]", "", t)) >= 4])

                return self._extract_key_from_texts(rec_texts)
            finally:
                os.unlink(roi_path)

        except Exception as e:
            logger.debug("ROI crop failed", error=str(e))
            return None

    def _try_roi_with_server(self, image: np.ndarray) -> str | None:
        """B6.E8: when keyword-based ROI exists but mobile_det missed the key,
        run server_det on the cropped ROI only. Cheaper alternative to
        server-on-full (~5s vs ~80s) and often more accurate because the
        recognizer focuses on a clean digit region.
        """
        try:
            import os
            import tempfile

            import cv2

            from .roi_detector import ROIDetector

            detector = ROIDetector(timeout=8)
            roi = detector.detect_access_key_region(image)
            if roi is None:
                return None

            if len(roi.shape) == 2:
                roi_color = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
            else:
                roi_color = roi
            scaled = cv2.resize(roi_color, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
                roi_path = f.name
                cv2.imwrite(roi_path, scaled)

            try:
                self._ensure_server_loaded()
                results = list(self._ocr_server.predict(roi_path))
                if not results:
                    return None
                rec_texts = results[0].get("rec_texts", [])
                if not rec_texts:
                    return None
                logger.debug("B6.E8 server-on-ROI", lines=len(rec_texts))
                key = self._extract_key_from_texts(rec_texts)
                if not key:
                    digit_lines = [
                        re.sub(r"[^0-9]", "", t)
                        for t in rec_texts
                        if len(re.sub(r"[^0-9]", "", t)) >= 4
                    ]
                    logger.debug("B6.E8 server-on-ROI no key", digit_lines=digit_lines[:6])
                return key
            finally:
                try:
                    os.unlink(roi_path)
                except Exception:
                    pass

        except Exception as e:
            logger.debug("B6.E8 server-on-ROI failed", error=str(e))
            return None

    def _retry_with_server(self, image_path: str) -> str | None:
        """Retry extraction with server_det model (heavier but more accurate)."""
        # (B1.E5 unsharp mask before server retry tested 2026-04-29: regression
        # 1→0 matches in smoke set — reverted)
        try:
            self._ensure_server_loaded()

            results = list(self._ocr_server.predict(image_path))
            if not results:
                return None

            rec_texts = results[0].get("rec_texts", [])
            if not rec_texts:
                return None

            return self._extract_key_from_texts(rec_texts)

        except Exception as e:
            logger.debug("PaddleOCR server retry failed", error=str(e))
            return None

    def _extract_key_from_texts(self, rec_texts: list[str]) -> str | None:
        """Apply all extraction strategies to a list of OCR text lines."""
        # S1: full text
        r = self.extractor.extract(" ".join(rec_texts))
        if r.success:
            return r.key

        # S2: digit-heavy lines
        dt = ""
        for t in rec_texts:
            d = re.sub(r"[^0-9]", "", t)
            if len(d) >= 4:
                dt += " " + d
        if dt:
            r = self.extractor.extract(dt)
            if r.success:
                return r.key

        # S3: single line with 44+ digits
        for t in rec_texts:
            d = re.sub(r"[^0-9]", "", t)
            if len(d) >= 44:
                r = self.extractor.extract(t)
                if r.success:
                    return r.key

        # S4: combine adjacent lines
        for i in range(len(rec_texts) - 1):
            d1 = re.sub(r"[^0-9]", "", rec_texts[i])
            d2 = re.sub(r"[^0-9]", "", rec_texts[i + 1])
            if len(d1) >= 8 and len(d2) >= 4 and 40 <= len(d1) + len(d2) <= 50:
                r = self.extractor.extract(d1 + d2)
                if r.success and r.key:
                    v = validate_access_key(r.key)
                    if v.is_valid:
                        return r.key

        # B6.E6: 3-line stitch — paddle splits the 44-digit key across 3 lines
        # on some layouts (e.g. server-on-ROI of 279735: 20+4+20 = 44). Iterate
        # triplets in digit-line space (filtering out non-digit lines like
        # "Chave de Acesso" labels that break physical adjacency). Mod-11 gates
        # FPs from arbitrary triplet combinations.
        digit_strs = [re.sub(r"[^0-9]", "", t) for t in rec_texts]
        digit_strs = [d for d in digit_strs if len(d) >= 2]
        for i in range(len(digit_strs) - 2):
            d1, d2, d3 = digit_strs[i], digit_strs[i + 1], digit_strs[i + 2]
            if (len(d1) >= 4 and len(d2) >= 2 and len(d3) >= 4
                    and len(d1) + len(d2) + len(d3) == 44):
                combined = d1 + d2 + d3
                r = self.extractor.extract(combined)
                if r.success and r.key:
                    v = validate_access_key(r.key)
                    if v.is_valid:
                        return r.key

        # S5: truncated key + neighbor
        for i, t in enumerate(rec_texts):
            d = re.sub(r"[^0-9]", "", t)
            if 38 <= len(d) <= 43:
                for j in [i - 1, i + 1]:
                    if 0 <= j < len(rec_texts):
                        nb = re.sub(r"[^0-9]", "", rec_texts[j])
                        for combo in [d + nb, nb + d]:
                            if len(combo) >= 44:
                                r = self.extractor.extract(combo[:50])
                                if r.success and r.key:
                                    v = validate_access_key(r.key)
                                    if v.is_valid:
                                        return r.key
        return None

    def _empty_result(self, time_ms: int, lines: int = 0, error: str | None = None) -> dict:
        return {
            "success": False,
            "key": None,
            "confidence": 0.0,
            "checksum_valid": False,
            "time_ms": time_ms,
            "lines_found": lines,
            "method": "paddle_ocr",
            "error": error,
        }
