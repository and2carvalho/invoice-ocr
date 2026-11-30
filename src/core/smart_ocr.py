"""
Smart OCR processor with adaptive multi-pass strategy.

This module implements a smarter OCR approach that:
1. Tries the best single-pass configuration first
2. Falls back to multi-pass only when needed
3. Uses structural validation to accept good results early
4. Provides detailed quality and confidence metrics
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np

from ..extraction.access_key import AccessKeyExtractor, ExtractedKey
from ..extraction.validator import UF_CODES, validate_access_key
from ..preprocessing.pipeline import ImagePreprocessor, PreprocessingOptions
from .roi_detector import ROIDetector


class ExtractionQuality(Enum):
    """Quality level of extraction."""
    HIGH = "high"           # High confidence, valid structure, can trust
    MEDIUM = "medium"       # Acceptable confidence, valid structure
    LOW = "low"             # Low confidence, needs review
    FAILED = "failed"       # Could not extract


@dataclass
class SmartOCRResult:
    """Result from smart OCR processing."""
    success: bool
    access_key: str | None
    confidence: float
    quality: ExtractionQuality
    checksum_valid: bool

    # Validation components
    uf: str | None = None
    uf_name: str | None = None
    model: str | None = None
    model_name: str | None = None
    cnpj: str | None = None

    # Processing details
    passes_used: int = 1
    total_candidates: int = 0
    processing_time_ms: int = 0

    # Quality metrics
    image_quality: float = 0.0
    blur_score: float = 0.0
    contrast_score: float = 0.0

    # Manual review
    requires_review: bool = False
    review_reason: str | None = None

    # All candidates found (for debugging)
    candidates: list[str] = field(default_factory=list)


class SmartOCRProcessor:
    """
    Smart OCR processor that adapts its strategy based on results.

    Strategy:
    1. Quick pass with optimal settings
    2. If high confidence + valid structure → return immediately
    3. If low confidence → try enhanced preprocessing
    4. If still low → try multiple passes and vote
    """

    def __init__(
        self,
        ocr_function: Callable[[np.ndarray, int], str],
        extractor: AccessKeyExtractor | None = None,
    ):
        """
        Initialize the smart OCR processor.

        Args:
            ocr_function: Function that takes (image, psm) and returns OCR text
            extractor: AccessKeyExtractor instance (creates new if None)
        """
        self.ocr_function = ocr_function
        self.extractor = extractor or AccessKeyExtractor()
        self.preprocessor = ImagePreprocessor(min_quality_score=0.15)
        self.roi_detector = ROIDetector()

    def process(self, image: np.ndarray) -> SmartOCRResult:
        """
        Process image with adaptive OCR strategy.

        Args:
            image: Input image as numpy array (BGR format)

        Returns:
            SmartOCRResult with extraction details
        """
        import time
        start_time = time.time()

        # Calculate image quality first
        quality_metrics = self._calculate_quality(image)

        # Check if image is processable
        if quality_metrics["overall"] < 0.15:
            return SmartOCRResult(
                success=False,
                access_key=None,
                confidence=0.0,
                quality=ExtractionQuality.FAILED,
                checksum_valid=False,
                image_quality=quality_metrics["overall"],
                blur_score=quality_metrics["blur"],
                contrast_score=quality_metrics["contrast"],
                requires_review=True,
                review_reason="Qualidade de imagem muito baixa para OCR",
                processing_time_ms=int((time.time() - start_time) * 1000),
            )

        # PRE-PASS: Try ROI detection for faster extraction
        roi = self.roi_detector.detect_access_key_region(image)
        if roi is not None:
            roi_result = self._try_extraction(roi, "standard", quality_metrics)
            if roi_result.quality == ExtractionQuality.HIGH:
                roi_result.processing_time_ms = int((time.time() - start_time) * 1000)
                return roi_result

        # PASS 1: Standard preprocessing (full image)
        result = self._try_extraction(image, "standard", quality_metrics)
        if result.quality == ExtractionQuality.HIGH:
            result.processing_time_ms = int((time.time() - start_time) * 1000)
            return result

        # PASS 2: Enhanced contrast (if first pass wasn't good enough)
        if result.quality in (ExtractionQuality.LOW, ExtractionQuality.FAILED):
            enhanced_result = self._try_extraction(image, "enhanced", quality_metrics)
            enhanced_result.passes_used = 2

            if enhanced_result.quality == ExtractionQuality.HIGH:
                enhanced_result.processing_time_ms = int((time.time() - start_time) * 1000)
                return enhanced_result

            # Keep the better result
            if self._is_better_result(enhanced_result, result):
                result = enhanced_result
                result.passes_used = 2

        # Early exit: if first 2 passes found zero candidates, skip remaining
        if result.quality == ExtractionQuality.FAILED and result.total_candidates == 0:
            result.processing_time_ms = int((time.time() - start_time) * 1000)
            return result

        # PASS 3: Adaptive threshold (for low contrast images)
        if result.quality in (ExtractionQuality.LOW, ExtractionQuality.FAILED):
            adaptive_result = self._try_extraction(image, "adaptive", quality_metrics)
            adaptive_result.passes_used = 3

            if adaptive_result.quality == ExtractionQuality.HIGH:
                adaptive_result.processing_time_ms = int((time.time() - start_time) * 1000)
                return adaptive_result

            if self._is_better_result(adaptive_result, result):
                result = adaptive_result
                result.passes_used = 3

        # PASS 4: Sharpened (for blurry images)
        if quality_metrics["blur"] < 0.5 and result.quality in (ExtractionQuality.LOW, ExtractionQuality.FAILED):
            sharp_result = self._try_extraction(image, "sharpened", quality_metrics)
            sharp_result.passes_used = 4

            if sharp_result.quality == ExtractionQuality.HIGH:
                sharp_result.processing_time_ms = int((time.time() - start_time) * 1000)
                return sharp_result

            if self._is_better_result(sharp_result, result):
                result = sharp_result
                result.passes_used = 4

        result.processing_time_ms = int((time.time() - start_time) * 1000)
        return result

    def _try_extraction(
        self,
        image: np.ndarray,
        mode: str,
        quality_metrics: dict[str, float]
    ) -> SmartOCRResult:
        """Try extraction with a specific preprocessing mode."""
        # Preprocess image
        processed = self._preprocess(image, mode)

        # Run OCR
        try:
            text = self.ocr_function(processed, 6)  # PSM 6 = uniform block of text
        except Exception:
            text = ""

        # Extract keys
        extraction = self.extractor.extract(text)

        # Find best valid candidate
        best_key = None
        confidence = 0.0
        checksum_valid = False
        uf = None
        uf_name = None
        model = None
        model_name = None
        cnpj = None

        valid_candidates = [c for c in extraction.candidates if c.checksum_valid]

        if valid_candidates:
            # Sort by: has valid UF, has valid model, confidence
            def score_candidate(c: ExtractedKey) -> tuple[bool, bool, float]:
                v = validate_access_key(c.value)
                has_uf = v.components and getattr(v.components, 'uf', '') in UF_CODES
                has_model = v.components and getattr(v.components, 'model', '') in ('55', '65')
                return (bool(has_uf), bool(has_model), c.confidence)

            valid_candidates.sort(key=score_candidate, reverse=True)
            best = valid_candidates[0]
            best_key = best.value
            confidence = best.confidence
            checksum_valid = True

            # Get components
            validation = validate_access_key(best_key)
            if validation.components:
                uf = getattr(validation.components, 'uf', None)
                uf_name = getattr(validation.components, 'uf_name', None)
                model = getattr(validation.components, 'model', None)
                model_name = getattr(validation.components, 'model_name', None)
                cnpj = getattr(validation.components, 'cnpj', None)

        # Determine quality level
        quality = self._determine_quality(
            best_key, confidence, uf, model, quality_metrics
        )

        # Check if manual review is needed
        requires_review, review_reason = self._check_review_needed(
            best_key, confidence, quality, uf, model, quality_metrics
        )

        return SmartOCRResult(
            success=quality in (ExtractionQuality.HIGH, ExtractionQuality.MEDIUM),
            access_key=best_key,
            confidence=confidence,
            quality=quality,
            checksum_valid=checksum_valid,
            uf=uf,
            uf_name=uf_name,
            model=model,
            model_name=model_name,
            cnpj=cnpj,
            total_candidates=len(extraction.candidates),
            image_quality=quality_metrics["overall"],
            blur_score=quality_metrics["blur"],
            contrast_score=quality_metrics["contrast"],
            requires_review=requires_review,
            review_reason=review_reason,
            candidates=[c.value for c in extraction.candidates[:5]],  # Top 5
        )

    def _preprocess(self, image: np.ndarray, mode: str) -> np.ndarray:
        """Apply preprocessing based on mode.

        Uses ImagePreprocessor as base (grayscale, resize, deskew, denoise, CLAHE)
        then applies mode-specific enhancements on top.
        """
        if mode == "standard":
            # Full pipeline: grayscale + resize + deskew + denoise + CLAHE
            result = self.preprocessor.process(image)
            return result.image

        # For other modes, use pipeline base WITHOUT contrast/binarization
        # so we can apply our own variant
        options = PreprocessingOptions(enhance_contrast=False)
        result = self.preprocessor.process(image, options)
        base = result.image

        if mode == "enhanced":
            # More aggressive CLAHE + histogram equalization
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
            enhanced = clahe.apply(base)
            return cv2.equalizeHist(enhanced)

        elif mode == "adaptive":
            # CLAHE + adaptive thresholding
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(base)
            return cv2.adaptiveThreshold(
                enhanced, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                blockSize=11,
                C=2
            )

        elif mode == "sharpened":
            # CLAHE + unsharp masking
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(base)
            gaussian = cv2.GaussianBlur(enhanced, (0, 0), 3)
            return cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)

        return base

    def _calculate_quality(self, image: np.ndarray) -> dict[str, float]:
        """Calculate image quality metrics."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Blur score (Laplacian variance)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        blur_score = min(laplacian_var / 500.0, 1.0)

        # Contrast score
        contrast = gray.std() / 128.0
        contrast_score = min(contrast, 1.0)

        # Brightness score
        mean_brightness = gray.mean() / 255.0
        if mean_brightness < 0.2:
            brightness_score = mean_brightness / 0.2
        elif mean_brightness > 0.8:
            brightness_score = (1.0 - mean_brightness) / 0.2
        else:
            brightness_score = 1.0

        # Overall
        overall = (blur_score * 0.4 + contrast_score * 0.4 + brightness_score * 0.2)

        return {
            "blur": round(float(blur_score), 3),
            "contrast": round(float(contrast_score), 3),
            "brightness": round(float(brightness_score), 3),
            "overall": round(float(overall), 3),
        }

    def _determine_quality(
        self,
        key: str | None,
        confidence: float,
        uf: str | None,
        model: str | None,
        quality_metrics: dict[str, float],
    ) -> ExtractionQuality:
        """Determine the quality level of the extraction."""
        if key is None:
            return ExtractionQuality.FAILED

        has_valid_uf = uf in UF_CODES if uf else False
        has_valid_model = model in ('55', '65') if model else False

        # HIGH: Good confidence + valid structure
        if confidence >= 0.8 and has_valid_uf and has_valid_model:
            return ExtractionQuality.HIGH

        if confidence >= 0.7 and has_valid_uf:
            return ExtractionQuality.HIGH

        # MEDIUM: Acceptable confidence or valid structure
        if confidence >= 0.6 and has_valid_uf:
            return ExtractionQuality.MEDIUM

        if confidence >= 0.5 and has_valid_uf and has_valid_model:
            return ExtractionQuality.MEDIUM

        # LOW: Everything else with a key
        return ExtractionQuality.LOW

    def _check_review_needed(
        self,
        key: str | None,
        confidence: float,
        quality: ExtractionQuality,
        uf: str | None,
        model: str | None,
        quality_metrics: dict[str, float],
    ) -> tuple[bool, str | None]:
        """Determine if manual review is needed."""
        if key is None:
            if quality_metrics["overall"] < 0.3:
                return True, "Imagem de baixa qualidade - nenhuma chave encontrada"
            return True, "Nenhuma chave de acesso válida encontrada"

        if quality == ExtractionQuality.LOW:
            if uf not in UF_CODES:
                return True, "Código UF não reconhecido - verificar chave"
            if model not in ('55', '65'):
                return True, "Modelo de documento não reconhecido - verificar chave"
            return True, "Baixa confiança na extração - verificar chave"

        if quality_metrics["overall"] < 0.3 and quality != ExtractionQuality.HIGH:
            return True, "Qualidade de imagem baixa - confirmar chave extraída"

        return False, None

    def _is_better_result(self, new: SmartOCRResult, old: SmartOCRResult) -> bool:
        """Compare two results and return True if new is better."""
        # Prefer valid keys over none
        if new.access_key and not old.access_key:
            return True
        if not new.access_key:
            return False

        # Prefer higher quality
        quality_order = {
            ExtractionQuality.HIGH: 3,
            ExtractionQuality.MEDIUM: 2,
            ExtractionQuality.LOW: 1,
            ExtractionQuality.FAILED: 0,
        }
        if quality_order[new.quality] > quality_order[old.quality]:
            return True
        if quality_order[new.quality] < quality_order[old.quality]:
            return False

        # Prefer valid UF
        new_has_uf = new.uf in UF_CODES if new.uf else False
        old_has_uf = old.uf in UF_CODES if old.uf else False
        if new_has_uf and not old_has_uf:
            return True

        # Prefer higher confidence
        return new.confidence > old.confidence
