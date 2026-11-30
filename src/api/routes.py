"""API route handlers."""

import base64
import io
import time

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, status
from PIL import Image

from ..config import get_settings
from ..core.hybrid_extractor import ExtractionMethod, HybridExtractionResult, HybridExtractor
from ..core.ocr_engine import OcrEngine, create_ocr_engine
from ..core.qr_reader import check_pyzbar_available
from ..extraction.validator import validate_access_key
from ..feedback.error_classifier import ErrorClassifier, ErrorCode
from .schemas import (
    ErrorDetailsResponse,
    HealthResponse,
    ImageQualityResponse,
    PartialDataResponse,
    PossibleKeyResponse,
    ProcessDataResponse,
    ProcessErrorResponse,
    ProcessRequest,
    ProcessResponse,
    ValidateKeyRequest,
    ValidateKeyResponse,
    ValidationResultResponse,
)
from .schemas import (
    ExtractionMethod as SchemaExtractionMethod,
)
from .schemas import (
    ExtractionQuality as SchemaExtractionQuality,
)

router = APIRouter()

# Global state
_start_time = time.time()
_ocr_engine: OcrEngine | None = None
_error_classifier: ErrorClassifier | None = None


def get_ocr_engine() -> OcrEngine:
    """Get or create OCR engine singleton."""
    global _ocr_engine
    if _ocr_engine is None:
        settings = get_settings()
        _ocr_engine = create_ocr_engine(
            engine_type=settings.ocr_engine,
            lang=settings.tesseract_lang,
        )
    return _ocr_engine


def get_error_classifier() -> ErrorClassifier:
    """Get or create error classifier singleton."""
    global _error_classifier
    if _error_classifier is None:
        _error_classifier = ErrorClassifier()
    return _error_classifier


def decode_base64_image(base64_string: str) -> np.ndarray:
    """
    Decode base64 string to numpy array.

    Args:
        base64_string: Base64 encoded image

    Returns:
        Image as numpy array (BGR format)

    Raises:
        HTTPException: If decoding fails
    """
    try:
        # Remove data URL prefix if present
        if "," in base64_string:
            base64_string = base64_string.split(",")[1]

        # Decode base64
        image_bytes = base64.b64decode(base64_string)

        # Open with PIL to handle various formats
        pil_image: Image.Image = Image.open(io.BytesIO(image_bytes))

        # Convert to RGB if necessary
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")

        # Convert to numpy array (RGB)
        rgb_array = np.array(pil_image)

        # Convert RGB to BGR for OpenCV
        bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

        return bgr_array

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to decode image: {str(e)}",
        ) from e


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    settings = get_settings()
    ocr_engine = get_ocr_engine()

    return HealthResponse(
        status="healthy",
        version="0.1.0",
        ocr_engine=settings.ocr_engine,
        ocr_engine_available=ocr_engine.is_available(),
        qr_reader_available=check_pyzbar_available(),
        uptime_seconds=time.time() - _start_time,
    )


@router.post("/process", response_model=ProcessResponse)
async def process_image(request: ProcessRequest) -> ProcessResponse:
    """
    Process an image and extract the access key.

    This endpoint uses a hybrid extraction strategy:
    1. First tries QR code reading (fast, ~20ms, 99%+ accuracy)
    2. Falls back to OCR if QR fails (~1000ms, ~70% accuracy)
    3. Returns structured feedback for mobile app

    The response includes:
    - access_key: The extracted 44-digit key (if successful)
    - requires_review: Flag indicating if manual review is needed
    - review_reason: Human-readable reason for review
    - image_quality: Quality metrics for feedback to user
    - error.suggestions: Actionable suggestions in Portuguese
    """
    settings = get_settings()

    # Check image size
    image_size_mb = len(request.image) * 3 / 4 / (1024 * 1024)  # Approximate decoded size
    if image_size_mb > settings.max_image_size_mb:
        classifier = get_error_classifier()
        error = classifier.get_error(ErrorCode.IMAGE_TOO_LARGE)
        return ProcessResponse(
            success=False,
            error=ProcessErrorResponse(
                code=error.code.value,
                message=error.message,
                details=ErrorDetailsResponse(
                    reason="image_too_large",
                    suggestions=error.suggestions,
                ),
            ),
        )

    # Decode image
    try:
        image = decode_base64_image(request.image)
    except HTTPException:
        raise
    except Exception as e:
        classifier = get_error_classifier()
        error = classifier.get_error(ErrorCode.UNSUPPORTED_FORMAT)
        return ProcessResponse(
            success=False,
            error=ProcessErrorResponse(
                code=error.code.value,
                message=error.message,
                details=ErrorDetailsResponse(
                    reason=str(e),
                    suggestions=error.suggestions,
                ),
            ),
        )

    # Get hybrid extractor with options from request
    use_qr = request.options.extraction.use_qr_code
    validate_with_ocr = request.options.extraction.validate_with_ocr

    # Create extractor instance (not singleton to respect request options)
    ocr_engine = get_ocr_engine()
    hybrid_extractor = HybridExtractor(
        ocr_function=lambda img, psm: ocr_engine.process(img).text,
        use_qr=use_qr,
        use_paddle=get_settings().use_paddle_ocr,
        validate_with_ocr=validate_with_ocr,
    )

    # Process image with hybrid extraction
    result = hybrid_extractor.process(image)

    # Build response based on result
    if result.success and result.access_key:
        return _build_success_response(result)
    else:
        return _build_failure_response(result)


def _build_success_response(result: HybridExtractionResult) -> ProcessResponse:
    """Build successful response from hybrid extraction result."""
    if result.access_key is None:
        raise ValueError("Successful extraction requires an access key")
    warnings = []

    # Add warnings based on extraction details
    if result.requires_review:
        warnings.append(result.review_reason or "Verificação manual recomendada")

    if result.image_quality < 0.5:
        warnings.append("Qualidade de imagem abaixo do ideal")

    # Map extraction method to schema enum
    method_mapping = {
        ExtractionMethod.QR_CODE: SchemaExtractionMethod.QR_CODE,
        ExtractionMethod.OCR: SchemaExtractionMethod.OCR,
        ExtractionMethod.PADDLE_OCR: SchemaExtractionMethod.OCR,
        ExtractionMethod.GEMINI: SchemaExtractionMethod.OCR,
        ExtractionMethod.BOTH_MATCHED: SchemaExtractionMethod.BOTH_MATCHED,
        ExtractionMethod.BOTH_DIFFERENT: SchemaExtractionMethod.BOTH_DIFFERENT,
        ExtractionMethod.NONE: SchemaExtractionMethod.NONE,
    }

    # Determine quality level
    if result.confidence >= 0.8 and result.method == ExtractionMethod.QR_CODE:
        quality = SchemaExtractionQuality.HIGH
    elif result.confidence >= 0.7:
        quality = SchemaExtractionQuality.HIGH
    elif result.confidence >= 0.5:
        quality = SchemaExtractionQuality.MEDIUM
    else:
        quality = SchemaExtractionQuality.LOW

    return ProcessResponse(
        success=True,
        data=ProcessDataResponse(
            access_key=result.access_key,
            confidence=result.confidence,
            extraction_method=method_mapping.get(result.method, SchemaExtractionMethod.NONE),
            extraction_quality=quality,
            validation=ValidationResultResponse(
                format_valid=len(result.access_key) == 44 if result.access_key else False,
                checksum_valid=result.checksum_valid,
                uf_code=result.uf,
                uf_name=result.uf_name,
                year_month=result.access_key[2:6] if result.access_key else None,
                cnpj=result.cnpj,
                model=result.model,
                model_name=result.model_name,
                series=result.access_key[22:25] if result.access_key else None,
                invoice_number=result.access_key[25:34] if result.access_key else None,
            ),
            image_quality=ImageQualityResponse(
                overall=result.image_quality,
                blur_score=result.blur_score,
                contrast_score=result.contrast_score,
                brightness_score=1.0,  # Not calculated in hybrid extractor
            ),
            requires_review=result.requires_review,
            review_reason=result.review_reason,
            processing_time_ms=result.processing_time_ms,
            passes_used=1,  # QR is single pass, OCR handles multi-pass internally
            qr_key=result.qr_key,
            ocr_key=result.ocr_key,
        ),
        warnings=warnings,
    )


def _build_failure_response(result: HybridExtractionResult) -> ProcessResponse:
    """Build failure response with actionable feedback."""
    classifier = get_error_classifier()

    # Determine error based on quality and extraction results
    if result.image_quality < 0.3:
        if result.blur_score < 0.3:
            error = classifier.get_error(ErrorCode.IMAGE_TOO_BLURRY)
        elif result.contrast_score < 0.3:
            error = classifier.get_error(ErrorCode.LOW_CONTRAST)
        else:
            error = classifier.get_error(ErrorCode.EXTRACTION_FAILED)
    elif result.access_key and not result.checksum_valid:
        error = classifier.get_error(ErrorCode.INVALID_CHECKSUM)
    elif not result.qr_success and not result.ocr_success:
        error = classifier.get_error(ErrorCode.NO_TEXT_DETECTED)
    else:
        error = classifier.get_error(ErrorCode.EXTRACTION_FAILED)

    # Build partial data if we have any candidates
    partial_data = None
    if result.access_key:
        partial_data = PartialDataResponse(
            possible_keys=[
                PossibleKeyResponse(
                    value=result.access_key,
                    confidence=result.confidence,
                    checksum_valid=result.checksum_valid,
                    invalid_positions=[],
                )
            ],
            qr_detected=result.qr_attempted and result.qr_key is not None,
            qr_data=result.qr_key,
        )

    warnings = []
    if result.image_quality < 0.5:
        warnings.append("Qualidade de imagem baixa detectada")
    if result.requires_review:
        warnings.append(result.review_reason or "Verificação necessária")

    return ProcessResponse(
        success=False,
        error=ProcessErrorResponse(
            code=error.code.value,
            message=error.message,
            details=ErrorDetailsResponse(
                reason=result.review_reason or error.code.value.lower(),
                confidence=result.confidence if result.confidence > 0 else None,
                suggestions=error.suggestions,
                image_quality=ImageQualityResponse(
                    overall=result.image_quality,
                    blur_score=result.blur_score,
                    contrast_score=result.contrast_score,
                    brightness_score=1.0,
                ) if result.image_quality > 0 else None,
            ),
        ),
        partial_data=partial_data,
        warnings=warnings,
    )


@router.post("/validate", response_model=ValidateKeyResponse)
async def validate_key(request: ValidateKeyRequest) -> ValidateKeyResponse:
    """
    Validate an access key without image processing.

    Useful for validating manually entered keys.
    """
    result = validate_access_key(request.access_key)

    return ValidateKeyResponse(
        is_valid=result.is_valid,
        validation=ValidationResultResponse(
            format_valid=result.format_valid,
            checksum_valid=result.checksum_valid,
            uf_code=result.components.uf if result.components else None,
            uf_name=result.components.uf_name if result.components else None,
            year_month=result.components.year_month if result.components else None,
            cnpj=result.components.cnpj if result.components else None,
            model=result.components.model if result.components else None,
            model_name=result.components.model_name if result.components else None,
            invoice_number=result.components.number if result.components else None,
        ),
        error=result.error,
    )
