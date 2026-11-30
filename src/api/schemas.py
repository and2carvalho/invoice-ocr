"""Pydantic schemas for API request/response models."""

from enum import Enum

from pydantic import BaseModel, Field

# Enums


class ExtractionMethod(str, Enum):
    """Method used to extract the access key."""

    QR_CODE = "qr_code"
    OCR = "ocr"
    BOTH_MATCHED = "both_matched"  # QR and OCR found same key
    BOTH_DIFFERENT = "both_different"  # QR and OCR found different keys
    NONE = "none"


class ExtractionQuality(str, Enum):
    """Quality level of extraction."""

    HIGH = "high"  # High confidence, valid structure, can trust
    MEDIUM = "medium"  # Acceptable confidence, valid structure
    LOW = "low"  # Low confidence, needs review
    FAILED = "failed"  # Could not extract


# Request schemas


class PreprocessingOptionsRequest(BaseModel):
    """Preprocessing options for image processing."""

    auto_rotate: bool = Field(default=True, description="Automatically correct image rotation")
    enhance_contrast: bool = Field(default=True, description="Apply contrast enhancement")
    denoise: bool = Field(default=True, description="Apply noise reduction")


class ExtractionOptionsRequest(BaseModel):
    """Extraction options."""

    use_qr_code: bool = Field(default=True, description="Try QR code reading first")
    fallback_to_ocr: bool = Field(default=True, description="Fall back to OCR if QR fails")
    validate_with_ocr: bool = Field(
        default=False,
        description="Run OCR even if QR succeeds to cross-validate",
    )


class ProcessOptionsRequest(BaseModel):
    """Options for the /process endpoint."""

    timeout_seconds: int = Field(default=30, ge=1, le=120, description="Processing timeout")
    preprocessing: PreprocessingOptionsRequest = Field(default_factory=PreprocessingOptionsRequest)
    extraction: ExtractionOptionsRequest = Field(default_factory=ExtractionOptionsRequest)


class ProcessRequest(BaseModel):
    """Request body for /process endpoint."""

    image: str = Field(..., description="Base64 encoded image")
    options: ProcessOptionsRequest = Field(default_factory=ProcessOptionsRequest)


# Response schemas


class ValidationResultResponse(BaseModel):
    """Access key validation result with parsed components."""

    format_valid: bool = Field(..., description="Whether the format is valid (44 digits)")
    checksum_valid: bool = Field(..., description="Whether the checksum (module 11) is valid")
    uf_code: str | None = Field(default=None, description="State code (UF) - 2 digits")
    uf_name: str | None = Field(default=None, description="State name (e.g., 'SP', 'RJ')")
    year_month: str | None = Field(default=None, description="Year and month (AAMM)")
    cnpj: str | None = Field(default=None, description="Issuer CNPJ (14 digits)")
    model: str | None = Field(default=None, description="Invoice model code (55=NF-e, 65=NFC-e)")
    model_name: str | None = Field(default=None, description="Invoice model name (NF-e, NFC-e)")
    series: str | None = Field(default=None, description="Invoice series (3 digits)")
    invoice_number: str | None = Field(default=None, description="Invoice number (9 digits)")


class ImageQualityResponse(BaseModel):
    """Image quality metrics."""

    overall: float = Field(..., ge=0, le=1, description="Overall quality score (0-1)")
    blur_score: float = Field(..., ge=0, le=1, description="Blur detection score (0=blurry, 1=sharp)")
    contrast_score: float = Field(..., ge=0, le=1, description="Contrast score (0=low, 1=high)")
    brightness_score: float = Field(
        default=1.0, ge=0, le=1, description="Brightness score (0=dark/bright, 1=optimal)"
    )


class ProcessDataResponse(BaseModel):
    """Successful processing data - matches invoice service requirements."""

    # Core fields
    access_key: str = Field(..., description="44-digit access key")
    confidence: float = Field(..., ge=0, le=1, description="Confidence score (0-1)")

    # Extraction details
    extraction_method: ExtractionMethod = Field(..., description="Method used for extraction")
    extraction_quality: ExtractionQuality = Field(..., description="Quality level of extraction")

    # Parsed components (from access key)
    validation: ValidationResultResponse = Field(..., description="Validation and parsed components")

    # Image quality metrics
    image_quality: ImageQualityResponse = Field(..., description="Image quality metrics")

    # Review flags
    requires_review: bool = Field(default=False, description="Whether manual review is needed")
    review_reason: str | None = Field(default=None, description="Reason for manual review")

    # Processing details
    processing_time_ms: int = Field(..., description="Processing time in milliseconds")
    passes_used: int = Field(default=1, description="Number of OCR passes used")

    # QR vs OCR comparison (when both are used)
    qr_key: str | None = Field(default=None, description="Key from QR code (if detected)")
    ocr_key: str | None = Field(default=None, description="Key from OCR (if used)")


class ErrorDetailsResponse(BaseModel):
    """Error details."""

    reason: str | None = Field(default=None, description="Specific reason for the error")
    confidence: float | None = Field(default=None, description="Confidence at failure point")
    suggestions: list[str] = Field(default_factory=list, description="Suggestions to fix the issue")
    image_quality: ImageQualityResponse | None = Field(
        default=None, description="Image quality (even on failure)"
    )


class ProcessErrorResponse(BaseModel):
    """Error response."""

    code: str = Field(..., description="Error code")
    message: str = Field(..., description="Human-readable error message")
    details: ErrorDetailsResponse | None = Field(default=None, description="Additional error details")


class PossibleKeyResponse(BaseModel):
    """A possible (partial) key candidate."""

    value: str = Field(..., description="Partial key value (may contain ? for unreadable digits)")
    confidence: float = Field(..., ge=0, le=1, description="Confidence score")
    checksum_valid: bool = Field(default=False, description="Whether checksum is valid")
    invalid_positions: list[int] = Field(
        default_factory=list, description="Positions of invalid/unreadable digits"
    )


class PartialDataResponse(BaseModel):
    """Partial data when extraction fails."""

    possible_keys: list[PossibleKeyResponse] = Field(
        default_factory=list, description="List of possible key candidates"
    )
    qr_detected: bool = Field(default=False, description="Whether QR code was detected")
    qr_data: str | None = Field(default=None, description="Raw QR data (if detected but invalid)")


class ProcessResponse(BaseModel):
    """Response for /process endpoint."""

    success: bool = Field(..., description="Whether extraction was successful")
    data: ProcessDataResponse | None = Field(default=None, description="Extracted data (on success)")
    error: ProcessErrorResponse | None = Field(default=None, description="Error details (on failure)")
    partial_data: PartialDataResponse | None = Field(
        default=None, description="Partial data when extraction partially succeeded"
    )
    warnings: list[str] = Field(default_factory=list, description="Non-fatal warnings")


# Health check schemas


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="Service status")
    version: str = Field(..., description="Service version")
    ocr_engine: str = Field(..., description="Active OCR engine")
    ocr_engine_available: bool = Field(..., description="Whether OCR engine is available")
    qr_reader_available: bool = Field(..., description="Whether QR code reader is available")
    uptime_seconds: float = Field(..., description="Service uptime in seconds")


# Validation endpoint schemas


class ValidateKeyRequest(BaseModel):
    """Request for /validate endpoint."""

    access_key: str = Field(..., min_length=44, max_length=44, description="44-digit access key")


class ValidateKeyResponse(BaseModel):
    """Response for /validate endpoint."""

    is_valid: bool = Field(..., description="Whether the key is valid")
    validation: ValidationResultResponse = Field(..., description="Validation details")
    error: str | None = Field(default=None, description="Error message if invalid")
