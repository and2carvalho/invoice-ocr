"""
Hybrid access key extractor combining QR Code and OCR.

This module implements a two-stage extraction strategy:
1. First, try to read the access key from QR code (fast and reliable)
2. If QR fails, fall back to OCR with smart preprocessing

This approach maximizes accuracy while minimizing processing time.
"""

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import structlog

from ..extraction.validator import validate_access_key
from .paddle_ocr_engine import PaddleOCREngine
from .qr_reader import QRCodeReader, QRReadResult, check_pyzbar_available
from .smart_ocr import ExtractionQuality, SmartOCRProcessor, SmartOCRResult
from .vision_llm_engine import VisionLLMEngine


def _default_cross_engine_threshold() -> float | None:
    """Resolve default for cross_engine_threshold. Env var wins, else 1.0
    (always-on, B8 validated 2026-05-01: +14.60pp on full 1137, 0 regressions).
    Set OCR_CROSS_ENGINE_THRESHOLD to a float (e.g. 0.7) to gate by Tesseract
    confidence, or to "off" to disable cross-engine override entirely.
    """
    raw = os.environ.get("OCR_CROSS_ENGINE_THRESHOLD")
    if raw is None:
        return 1.0
    if raw.strip().lower() in ("off", "none", ""):
        return None
    try:
        return float(raw)
    except ValueError:
        return 1.0


class ExtractionMethod(Enum):
    """Method used to extract access key."""
    QR_CODE = "qr_code"
    OCR = "ocr"
    PADDLE_OCR = "paddle_ocr"
    GEMINI = "gemini"
    BOTH_MATCHED = "both_matched"  # QR and OCR found same key
    BOTH_DIFFERENT = "both_different"  # QR and OCR found different keys
    NONE = "none"


@dataclass
class HybridExtractionResult:
    """Result from hybrid extraction."""
    success: bool
    access_key: str | None
    method: ExtractionMethod
    confidence: float

    # Validation
    checksum_valid: bool
    uf: str | None = None
    uf_name: str | None = None
    model: str | None = None
    model_name: str | None = None
    cnpj: str | None = None

    # Processing details
    processing_time_ms: int = 0
    qr_attempted: bool = False
    qr_success: bool = False
    ocr_attempted: bool = False
    ocr_success: bool = False

    # Keys found by each method
    qr_key: str | None = None
    ocr_key: str | None = None
    paddle_key: str | None = None
    paddle_attempted: bool = False
    paddle_success: bool = False
    paddle_error: str | None = None
    gemini_key: str | None = None
    gemini_attempted: bool = False
    gemini_success: bool = False

    # Quality metrics
    image_quality: float = 0.0
    blur_score: float = 0.0
    contrast_score: float = 0.0

    # Review flags
    requires_review: bool = False
    review_reason: str | None = None


class HybridExtractor:
    """
    Hybrid extractor that combines QR code reading with OCR.

    Strategy:
    1. Try QR code first (fast, ~50ms, high accuracy)
    2. If QR fails or returns invalid key, try OCR
    3. If both find keys, compare them for validation
    """

    def __init__(
        self,
        ocr_function: Callable[[np.ndarray, int], str],
        use_qr: bool = True,
        use_paddle: bool = False,
        validate_with_ocr: bool = False,  # If True, run OCR even if QR succeeds to validate
        cross_engine_threshold: float | None = -1.0,
    ):
        """
        Initialize the hybrid extractor.

        Args:
            ocr_function: Function that takes (image, psm) and returns OCR text
            use_qr: Whether to try QR code reading first
            use_paddle: Whether to use PaddleOCR as fallback (layer 3)
            validate_with_ocr: If True, always run OCR to cross-validate QR results
            cross_engine_threshold: B8. If a float, run Paddle for cross-engine
                validation when Tesseract emits a Mod-11-valid key with
                confidence <= threshold (1.0 = always-on). If None, the
                old behaviour (Paddle only on Tesseract failure). Default
                sentinel -1.0 means "consult OCR_CROSS_ENGINE_THRESHOLD env
                var, else 1.0". Existing _determine_best_result Case 5 prefers
                Paddle on divergence; this gate just removes the early return.
                Validated 2026-05-01 (full 1137): 60.81% → 75.42% (+14.60pp,
                0 regressions, +24% latency).
        """
        self.use_qr = use_qr and check_pyzbar_available()
        self.validate_with_ocr = validate_with_ocr
        if cross_engine_threshold == -1.0:
            cross_engine_threshold = _default_cross_engine_threshold()
        self.cross_engine_threshold = cross_engine_threshold

        if self.use_qr:
            self.qr_reader = QRCodeReader()

        self.ocr_processor = SmartOCRProcessor(ocr_function=ocr_function)

        # Layer 3: PaddleOCR (lazy-loaded, only when needed)
        self.use_paddle = use_paddle
        self._paddle_engine: PaddleOCREngine | None = None

        # Layer 4: Vision LLM — Groq/Gemini (lazy-loaded, only as last resort)
        self._vision_engine: VisionLLMEngine | None = None

    def process(
        self,
        image: np.ndarray,
        expected_cnpj: str | None = None,
    ) -> HybridExtractionResult:
        """
        Process image to extract access key.

        Args:
            image: Input image as numpy array (BGR format)
            expected_cnpj: If provided, cross-validates extracted key's CNPJ
                          (positions 6-19) against this value. Rejects keys
                          from different invoices.

        Returns:
            HybridExtractionResult with extraction details
        """
        start_time = time.time()

        qr_result: QRReadResult | None = None
        ocr_result: SmartOCRResult | None = None

        # Stage 1: Try QR code
        if self.use_qr:
            qr_result = self.qr_reader.read(image)

            # If QR succeeded with valid key, we might be done
            if qr_result.success and qr_result.access_key:
                validation = validate_access_key(qr_result.access_key)

                if validation.is_valid and not self.validate_with_ocr:
                    # QR success, no need for OCR
                    return self._build_result(
                        qr_result=qr_result,
                        ocr_result=None,
                        paddle_result=None,
                        gemini_result=None,
                        start_time=start_time,
                        expected_cnpj=expected_cnpj,
                    )

        # Stage 2: Run OCR (either QR failed or we need validation)
        ocr_result = self.ocr_processor.process(image)

        # If Tesseract succeeded with valid key, return — UNLESS the result
        # is below cross_engine_threshold, in which case we let Paddle confirm
        # or override (Case 5 in _determine_best_result picks Paddle when both
        # engines emit Mod-11-valid keys that disagree).
        ocr_low_conf = (
            self.cross_engine_threshold is not None
            and ocr_result.confidence <= self.cross_engine_threshold
        )
        if ocr_result.success and ocr_result.checksum_valid and (not self.use_paddle or not ocr_low_conf):
            return self._build_result(
                qr_result=qr_result,
                ocr_result=ocr_result,
                paddle_result=None,
                gemini_result=None,
                start_time=start_time,
                expected_cnpj=expected_cnpj,
            )

        # Stage 3: PaddleOCR fallback (only when QR + Tesseract both failed)
        paddle_result = None
        if self.use_paddle:
            paddle_result = self._try_paddle(image)

            # If PaddleOCR succeeded, return
            if paddle_result and paddle_result.get("success"):
                return self._build_result(
                    qr_result=qr_result,
                    ocr_result=ocr_result,
                    paddle_result=paddle_result,
                    gemini_result=None,
                    start_time=start_time,
                    expected_cnpj=expected_cnpj,
                )

        # Stage 4: Gemini Flash (last resort, only when all others failed)
        gemini_result = self._try_vision_llm(image)

        # Build final result
        return self._build_result(
            qr_result=qr_result,
            ocr_result=ocr_result,
            paddle_result=paddle_result,
            gemini_result=gemini_result,
            start_time=start_time,
            expected_cnpj=expected_cnpj,
        )

    def _try_vision_llm(self, image: np.ndarray) -> dict[str, Any] | None:
        """Try Vision LLM extraction (Groq or Gemini). Only called as last resort."""
        try:
            if self._vision_engine is None:
                from ..config import get_settings
                settings = get_settings()
                if not settings.allow_cloud_vision:
                    return None
                self._vision_engine = VisionLLMEngine(
                    groq_api_key=settings.groq_api_key,
                    gemini_api_key=settings.gemini_api_key,
                    gemini_model=settings.gemini_model,
                )

            if not self._vision_engine.available:
                return None

            return self._vision_engine.extract(image)
        except Exception:
            return None

    def _try_paddle(self, image: np.ndarray) -> dict[str, Any] | None:
        """Try PaddleOCR extraction. Lazy-loads the engine on first call."""
        try:
            if self._paddle_engine is None:
                self._paddle_engine = PaddleOCREngine()

            if not self._paddle_engine.available:
                return {"success": False, "error": "PaddleUnavailable"}

            return self._paddle_engine.extract(image)
        except Exception as exc:
            structlog.get_logger().warning("PaddleOCR attempt failed", error_type=type(exc).__name__)
            return {"success": False, "error": type(exc).__name__}

    def _build_result(
        self,
        qr_result: QRReadResult | None,
        ocr_result: SmartOCRResult | None,
        paddle_result: dict[str, Any] | None,
        gemini_result: dict[str, Any] | None,
        start_time: float,
        expected_cnpj: str | None = None,
    ) -> HybridExtractionResult:
        """Build the final result combining QR, OCR, PaddleOCR, and Gemini results."""

        processing_time = int((time.time() - start_time) * 1000)

        qr_key = qr_result.access_key if qr_result else None
        ocr_key = ocr_result.access_key if ocr_result else None
        paddle_key_str = paddle_result.get("key") if paddle_result else None
        gemini_key_str = gemini_result.get("key") if gemini_result else None

        # Determine method and final key
        method, final_key, confidence = self._determine_best_result(
            qr_key, ocr_key, ocr_result, paddle_key_str, paddle_result,
            gemini_key_str, gemini_result,
        )

        # Validate final key
        checksum_valid = False
        uf = None
        uf_name = None
        model = None
        model_name = None
        cnpj = None

        if final_key:
            validation = validate_access_key(final_key)
            checksum_valid = validation.is_valid
            if validation.components:
                uf = getattr(validation.components, 'uf', None)
                uf_name = getattr(validation.components, 'uf_name', None)
                model = getattr(validation.components, 'model', None)
                model_name = getattr(validation.components, 'model_name', None)
                cnpj = getattr(validation.components, 'cnpj', None)

        # Cross-validate CNPJ if expected_cnpj was provided
        cnpj_mismatch = False
        if final_key and expected_cnpj and len(final_key) == 44:
            key_cnpj = final_key[6:20]
            expected = expected_cnpj.zfill(14)
            if key_cnpj != expected:
                cnpj_mismatch = True

        # Determine if review is needed
        requires_review, review_reason = self._check_review_needed(
            method, qr_key, ocr_key, ocr_result, checksum_valid, cnpj_mismatch
        )

        # Conservative acceptance policy:
        # OCR results require independent corroboration.
        if not requires_review and final_key:
            if (
                ocr_key
                and paddle_key_str
                and ocr_key != paddle_key_str
            ):
                requires_review = True
                review_reason = "Tesseract e PaddleOCR divergiram"

            elif method not in (
                ExtractionMethod.QR_CODE,
                ExtractionMethod.BOTH_MATCHED,
            ):
                requires_review = True
                review_reason = (
                    "Chave sem confirmação por fonte independente"
                )

        # Success if we have a valid key and CNPJ matches (if provided)
        success = final_key is not None and checksum_valid and not cnpj_mismatch

        return HybridExtractionResult(
            success=success,
            access_key=final_key,
            method=method,
            confidence=confidence,
            checksum_valid=checksum_valid,
            uf=uf,
            uf_name=uf_name,
            model=model,
            model_name=model_name,
            cnpj=cnpj,
            processing_time_ms=processing_time,
            qr_attempted=qr_result is not None,
            qr_success=qr_result.success if qr_result else False,
            ocr_attempted=ocr_result is not None,
            ocr_success=ocr_result.success if ocr_result else False,
            paddle_attempted=paddle_result is not None,
            paddle_success=bool(paddle_result.get("success", False)) if paddle_result else False,
            paddle_error=paddle_result.get("error") if paddle_result else None,
            gemini_attempted=gemini_result is not None,
            gemini_success=gemini_result.get("success", False) if gemini_result else False,
            qr_key=qr_key,
            ocr_key=ocr_key,
            paddle_key=paddle_key_str,
            gemini_key=gemini_key_str,
            image_quality=ocr_result.image_quality if ocr_result else 0.0,
            blur_score=ocr_result.blur_score if ocr_result else 0.0,
            contrast_score=ocr_result.contrast_score if ocr_result else 0.0,
            requires_review=requires_review,
            review_reason=review_reason,
        )

    def _determine_best_result(
        self,
        qr_key: str | None,
        ocr_key: str | None,
        ocr_result: SmartOCRResult | None,
        paddle_key: str | None = None,
        paddle_result: dict[str, Any] | None = None,
        gemini_key: str | None = None,
        gemini_result: dict[str, Any] | None = None,
    ) -> tuple[ExtractionMethod, str | None, float]:
        """Determine the best result from QR, Tesseract OCR, PaddleOCR, and Gemini."""

        # Case 1: Both QR and OCR found the same key
        if qr_key and ocr_key and qr_key == ocr_key:
            return ExtractionMethod.BOTH_MATCHED, qr_key, 1.0

        # Case 2: Both found different keys
        if qr_key and ocr_key and qr_key != ocr_key:
            qr_valid = validate_access_key(qr_key)
            ocr_valid = validate_access_key(ocr_key)

            if qr_valid.is_valid:
                return ExtractionMethod.BOTH_DIFFERENT, qr_key, 0.8

            if ocr_valid.is_valid:
                ocr_conf = ocr_result.confidence if ocr_result else 0.5
                return ExtractionMethod.BOTH_DIFFERENT, ocr_key, ocr_conf

            return ExtractionMethod.BOTH_DIFFERENT, qr_key, 0.5

        # Case 3: Only QR found key
        if qr_key and not ocr_key:
            qr_valid = validate_access_key(qr_key)
            conf = 1.0 if qr_valid.is_valid else 0.7
            return ExtractionMethod.QR_CODE, qr_key, conf

        # Case 4: Only Tesseract OCR found key
        if ocr_key and not qr_key and not paddle_key:
            ocr_conf = ocr_result.confidence if ocr_result else 0.5
            return ExtractionMethod.OCR, ocr_key, ocr_conf

        # Case 5: PaddleOCR found key (Tesseract may or may not have found one)
        if paddle_key:
            paddle_valid = validate_access_key(paddle_key)

            # If Tesseract also found a key, compare
            if ocr_key:
                if ocr_key == paddle_key:
                    # Both agree — high confidence
                    return ExtractionMethod.BOTH_MATCHED, paddle_key, 1.0

                ocr_valid = validate_access_key(ocr_key)
                # Prefer the one with valid checksum
                if paddle_valid.is_valid and not ocr_valid.is_valid:
                    return ExtractionMethod.PADDLE_OCR, paddle_key, 0.9
                if ocr_valid.is_valid and not paddle_valid.is_valid:
                    ocr_conf = ocr_result.confidence if ocr_result else 0.5
                    return ExtractionMethod.OCR, ocr_key, ocr_conf
                # Both valid but different — trust PaddleOCR (higher accuracy)
                if paddle_valid.is_valid:
                    return ExtractionMethod.PADDLE_OCR, paddle_key, 0.85

            # Only PaddleOCR found key
            conf = 0.9 if paddle_valid.is_valid else 0.6
            return ExtractionMethod.PADDLE_OCR, paddle_key, conf

        # Case 6: Only Tesseract found key (paddle was attempted but failed)
        if ocr_key:
            ocr_conf = ocr_result.confidence if ocr_result else 0.5
            return ExtractionMethod.OCR, ocr_key, ocr_conf

        # Case 7: Gemini found key (last resort)
        if gemini_key:
            gemini_valid = validate_access_key(gemini_key)
            conf = 0.95 if gemini_valid.is_valid else 0.5
            return ExtractionMethod.GEMINI, gemini_key, conf

        # Case 8: No engine found key
        return ExtractionMethod.NONE, None, 0.0

    def _check_review_needed(
        self,
        method: ExtractionMethod,
        qr_key: str | None,
        ocr_key: str | None,
        ocr_result: SmartOCRResult | None,
        checksum_valid: bool,
        cnpj_mismatch: bool = False,
    ) -> tuple[bool, str | None]:
        """Determine if manual review is needed."""

        # CNPJ cross-validation failed
        if cnpj_mismatch:
            return True, "CNPJ da chave extraída não corresponde ao estabelecimento esperado"

        # QR and OCR disagree
        if method == ExtractionMethod.BOTH_DIFFERENT:
            return True, "QR e OCR extraíram chaves diferentes"

        # No key found
        if method == ExtractionMethod.NONE:
            return True, "Nenhuma chave de acesso encontrada"

        # Invalid checksum
        if not checksum_valid:
            return True, "Chave extraída com checksum inválido"

        # Low OCR confidence
        if method == ExtractionMethod.OCR and ocr_result:
            if ocr_result.quality == ExtractionQuality.LOW:
                return True, "Baixa confiança na extração OCR"

        return False, None
