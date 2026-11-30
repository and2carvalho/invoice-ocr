"""Generated protocol buffer code for OCR service.

This module provides Python message classes compatible with the proto definitions.
For proper protobuf serialization, run the generation script or use betterproto.
"""

import json
from dataclasses import dataclass, field

# Enum values for ExtractionMethod
EXTRACTION_METHOD_UNSPECIFIED = 0
EXTRACTION_METHOD_QR_CODE = 1
EXTRACTION_METHOD_OCR = 2
EXTRACTION_METHOD_BOTH_MATCHED = 3
EXTRACTION_METHOD_BOTH_DIFFERENT = 4

# Enum values for ErrorType
ERROR_TYPE_UNSPECIFIED = 0
ERROR_TYPE_INVALID_IMAGE = 1
ERROR_TYPE_NO_QR_CODE = 2
ERROR_TYPE_OCR_FAILED = 3
ERROR_TYPE_LOW_CONFIDENCE = 4
ERROR_TYPE_INVALID_ACCESS_KEY = 5
ERROR_TYPE_TIMEOUT = 6
ERROR_TYPE_INTERNAL = 7


@dataclass
class ExtractionOptions:
    """Extraction options message."""
    use_qr_code: bool = True
    fallback_to_ocr: bool = True
    validate_checksum: bool = True
    # B5 P2 (sprint-4): cross-validate the extracted key's CNPJ (positions 6-19)
    # against this value. Empty string = no cross-check (today's behavior).
    # Mirror in proto/proto/ocr/v1/types.proto when the repo is approved.
    expected_cnpj: str = ""

    def HasField(self, field_name: str) -> bool:
        return hasattr(self, field_name) and getattr(self, field_name) is not None

    def SerializeToString(self) -> bytes:
        return json.dumps(self.__dict__).encode()

    @classmethod
    def FromString(cls, data: bytes) -> "ExtractionOptions":
        return cls(**json.loads(data.decode()))


@dataclass
class ExtractedFields:
    """Extracted fields from access key."""
    cnpj: str = ""
    number: str = ""
    series: str = ""
    issue_date: str = ""
    model: str = ""
    state_code: str = ""

    def CopyFrom(self, other: "ExtractedFields") -> None:
        self.cnpj = other.cnpj
        self.number = other.number
        self.series = other.series
        self.issue_date = other.issue_date
        self.model = other.model
        self.state_code = other.state_code

    def SerializeToString(self) -> bytes:
        return json.dumps(self.__dict__).encode()

    @classmethod
    def FromString(cls, data: bytes) -> "ExtractedFields":
        return cls(**json.loads(data.decode()))


@dataclass
class QualityMetrics:
    """Image quality metrics."""
    blur_score: float = 0.0
    contrast_score: float = 0.0
    width: int = 0
    height: int = 0

    def CopyFrom(self, other: "QualityMetrics") -> None:
        self.blur_score = other.blur_score
        self.contrast_score = other.contrast_score
        self.width = other.width
        self.height = other.height

    def SerializeToString(self) -> bytes:
        return json.dumps(self.__dict__).encode()

    @classmethod
    def FromString(cls, data: bytes) -> "QualityMetrics":
        return cls(**json.loads(data.decode()))


@dataclass
class ErrorInfo:
    """Error information."""
    type: int = ERROR_TYPE_UNSPECIFIED
    message: str = ""
    details: str = ""

    def CopyFrom(self, other: "ErrorInfo") -> None:
        self.type = other.type
        self.message = other.message
        self.details = other.details

    def SerializeToString(self) -> bytes:
        return json.dumps(self.__dict__).encode()

    @classmethod
    def FromString(cls, data: bytes) -> "ErrorInfo":
        return cls(**json.loads(data.decode()))


@dataclass
class ExtractAccessKeyRequest:
    """Request to extract access key."""
    image: bytes = field(default_factory=bytes)
    options: ExtractionOptions | None = None
    request_id: str = ""

    def __post_init__(self) -> None:
        if self.options is None:
            self.options = ExtractionOptions()

    def SerializeToString(self) -> bytes:
        data = {
            "image": self.image.hex() if self.image else "",
            "options": self.options.__dict__ if self.options else {},
            "request_id": self.request_id,
        }
        return json.dumps(data).encode()

    @classmethod
    def FromString(cls, data: bytes) -> "ExtractAccessKeyRequest":
        d = json.loads(data.decode())
        return cls(
            image=bytes.fromhex(d.get("image", "")),
            options=ExtractionOptions(**d.get("options", {})),
            request_id=d.get("request_id", ""),
        )


@dataclass
class ExtractAccessKeyResponse:
    """Response with extraction result."""
    success: bool = False
    access_key: str = ""
    method_used: int = EXTRACTION_METHOD_UNSPECIFIED
    confidence: float = 0.0
    requires_review: bool = False
    extracted_fields: ExtractedFields | None = None
    suggestions: list[str] = field(default_factory=list)
    quality_metrics: QualityMetrics | None = None
    processing_time_ms: int = 0
    error: ErrorInfo | None = None

    def __post_init__(self) -> None:
        if self.extracted_fields is None:
            self.extracted_fields = ExtractedFields()
        if self.quality_metrics is None:
            self.quality_metrics = QualityMetrics()
        if self.error is None:
            self.error = ErrorInfo()

    def SerializeToString(self) -> bytes:
        data = {
            "success": self.success,
            "access_key": self.access_key,
            "method_used": self.method_used,
            "confidence": self.confidence,
            "requires_review": self.requires_review,
            "extracted_fields": self.extracted_fields.__dict__ if self.extracted_fields else {},
            "suggestions": self.suggestions,
            "quality_metrics": self.quality_metrics.__dict__ if self.quality_metrics else {},
            "processing_time_ms": self.processing_time_ms,
            "error": self.error.__dict__ if self.error else {},
        }
        return json.dumps(data).encode()

    @classmethod
    def FromString(cls, data: bytes) -> "ExtractAccessKeyResponse":
        d = json.loads(data.decode())
        return cls(
            success=d.get("success", False),
            access_key=d.get("access_key", ""),
            method_used=d.get("method_used", EXTRACTION_METHOD_UNSPECIFIED),
            confidence=d.get("confidence", 0.0),
            requires_review=d.get("requires_review", False),
            extracted_fields=ExtractedFields(**d.get("extracted_fields", {})),
            suggestions=d.get("suggestions", []),
            quality_metrics=QualityMetrics(**d.get("quality_metrics", {})),
            processing_time_ms=d.get("processing_time_ms", 0),
            error=ErrorInfo(**d.get("error", {})),
        )


@dataclass
class ValidateAccessKeyRequest:
    """Request to validate access key."""
    access_key: str = ""

    def SerializeToString(self) -> bytes:
        return json.dumps({"access_key": self.access_key}).encode()

    @classmethod
    def FromString(cls, data: bytes) -> "ValidateAccessKeyRequest":
        d = json.loads(data.decode())
        return cls(access_key=d.get("access_key", ""))


@dataclass
class ValidateAccessKeyResponse:
    """Response with validation result."""
    valid: bool = False
    extracted_fields: ExtractedFields | None = None
    error_message: str = ""

    def __post_init__(self) -> None:
        if self.extracted_fields is None:
            self.extracted_fields = ExtractedFields()

    def SerializeToString(self) -> bytes:
        data = {
            "valid": self.valid,
            "extracted_fields": self.extracted_fields.__dict__ if self.extracted_fields else {},
            "error_message": self.error_message,
        }
        return json.dumps(data).encode()

    @classmethod
    def FromString(cls, data: bytes) -> "ValidateAccessKeyResponse":
        d = json.loads(data.decode())
        return cls(
            valid=d.get("valid", False),
            extracted_fields=ExtractedFields(**d.get("extracted_fields", {})),
            error_message=d.get("error_message", ""),
        )


@dataclass
class HealthCheckRequest:
    """Health check request (empty)."""

    def SerializeToString(self) -> bytes:
        return b"{}"

    @classmethod
    def FromString(cls, data: bytes) -> "HealthCheckRequest":
        return cls()


@dataclass
class HealthCheckResponse:
    """Health check response."""
    # Status enum values
    STATUS_UNSPECIFIED = 0
    STATUS_HEALTHY = 1
    STATUS_DEGRADED = 2
    STATUS_UNHEALTHY = 3

    status: int = STATUS_UNSPECIFIED
    version: str = ""
    components: dict[str, bool] = field(default_factory=dict)

    def SerializeToString(self) -> bytes:
        data = {
            "status": self.status,
            "version": self.version,
            "components": self.components,
        }
        return json.dumps(data).encode()

    @classmethod
    def FromString(cls, data: bytes) -> "HealthCheckResponse":
        d = json.loads(data.decode())
        return cls(
            status=d.get("status", cls.STATUS_UNSPECIFIED),
            version=d.get("version", ""),
            components=d.get("components", {}),
        )
