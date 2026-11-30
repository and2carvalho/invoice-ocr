"""OCR gRPC service implementation."""

import threading
import time
import uuid
from concurrent import futures

import cv2
import numpy as np
import structlog

import grpc

from ..config import get_settings
from ..core.hybrid_extractor import ExtractionMethod, HybridExtractor
from ..core.ocr_engine import create_ocr_engine
from ..extraction.validator import validate_access_key

# Import generated proto stubs
from . import ocr_pb2, ocr_pb2_grpc

logger = structlog.get_logger()


class OCRServiceServicer(ocr_pb2_grpc.OCRServiceServicer):
    """Implementation of the OCRService gRPC service."""

    def __init__(self) -> None:
        """Initialize the OCR servicer with required components."""
        settings = get_settings()

        # Initialize OCR engine
        self.ocr_engine = create_ocr_engine(
            engine_type=settings.ocr_engine,
            lang=settings.tesseract_lang,
            timeout=settings.tesseract_timeout_seconds,
        )

        # Initialize hybrid extractor
        def recognize(img: np.ndarray, psm: int) -> str:
            return self.ocr_engine.process(img).text

        self.extractor = HybridExtractor(
            ocr_function=recognize,
            use_qr=True,
            use_paddle=settings.use_paddle_ocr,
            validate_with_ocr=False,
        )

        self._extractor_lock = threading.Lock()
        self._version = "0.2.0"
        self._start_time = time.time()

        logger.info(
            "OCR gRPC servicer initialized",
            ocr_engine=settings.ocr_engine,
            tesseract_available=self.ocr_engine.is_available(),
        )

    def ExtractAccessKey(
        self,
        request: ocr_pb2.ExtractAccessKeyRequest,
        context: grpc.ServicerContext,
    ) -> ocr_pb2.ExtractAccessKeyResponse:
        """Extract access key from an invoice image."""
        request_id = request.request_id or str(uuid.uuid4())
        start_time = time.time()

        logger.info(
            "Processing ExtractAccessKey request",
            request_id=request_id,
            image_size=len(request.image),
        )

        try:
            # Decode image
            image_array = np.frombuffer(request.image, dtype=np.uint8)
            image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

            if image is None:
                return self._error_response(
                    ocr_pb2.ERROR_TYPE_INVALID_IMAGE,
                    "Failed to decode image",
                    "Image data is corrupted or in unsupported format",
                    start_time,
                )

            # Get extraction options
            options = request.options or ocr_pb2.ExtractionOptions()
            use_qr = options.use_qr_code if options.HasField("use_qr_code") else True
            fallback_ocr = options.fallback_to_ocr if options.HasField("fallback_to_ocr") else True
            expected_cnpj = (options.expected_cnpj or "").strip() or None

            # Configure extractor based on options
            with self._extractor_lock:
                self.extractor.use_qr = use_qr and hasattr(self.extractor, "qr_reader")
                self.extractor.validate_with_ocr = not fallback_ocr
                result = self.extractor.process(image, expected_cnpj=expected_cnpj)

            # Convert method enum
            method_map = {
                ExtractionMethod.QR_CODE: ocr_pb2.EXTRACTION_METHOD_QR_CODE,
                ExtractionMethod.OCR: ocr_pb2.EXTRACTION_METHOD_OCR,
                ExtractionMethod.PADDLE_OCR: ocr_pb2.EXTRACTION_METHOD_OCR,  # Maps to OCR for proto compat
                ExtractionMethod.GEMINI: ocr_pb2.EXTRACTION_METHOD_OCR,  # Maps to OCR for proto compat
                ExtractionMethod.BOTH_MATCHED: ocr_pb2.EXTRACTION_METHOD_BOTH_MATCHED,
                ExtractionMethod.BOTH_DIFFERENT: ocr_pb2.EXTRACTION_METHOD_BOTH_DIFFERENT,
                ExtractionMethod.NONE: ocr_pb2.EXTRACTION_METHOD_UNSPECIFIED,
            }

            processing_time = int((time.time() - start_time) * 1000)

            # Build response
            response = ocr_pb2.ExtractAccessKeyResponse(
                success=result.success,
                access_key=result.access_key or "",
                method_used=method_map.get(result.method, ocr_pb2.EXTRACTION_METHOD_UNSPECIFIED),
                confidence=result.confidence,
                requires_review=result.requires_review,
                processing_time_ms=processing_time,
            )

            # Add extracted fields if we have a valid key
            if result.access_key and result.checksum_valid:
                assert response.extracted_fields is not None
                response.extracted_fields.CopyFrom(
                    ocr_pb2.ExtractedFields(
                        cnpj=result.cnpj or "",
                        number="",  # Not directly available from validation
                        series="",
                        issue_date="",
                        model=result.model or "",
                        state_code=result.uf or "",
                    )
                )

            # Add quality metrics
            assert response.quality_metrics is not None
            response.quality_metrics.CopyFrom(
                ocr_pb2.QualityMetrics(
                    blur_score=result.blur_score,
                    contrast_score=result.contrast_score,
                    width=image.shape[1] if image is not None else 0,
                    height=image.shape[0] if image is not None else 0,
                )
            )

            # Add suggestions if review is needed
            if result.requires_review and result.review_reason:
                response.suggestions.append(result.review_reason)

            # Add error if not successful
            if not result.success:
                if result.method == ExtractionMethod.NONE:
                    assert response.error is not None
                    response.error.CopyFrom(
                        ocr_pb2.ErrorInfo(
                            type=ocr_pb2.ERROR_TYPE_OCR_FAILED,
                            message="No access key found",
                            details=result.review_reason or "Could not extract access key from image",
                        )
                    )
                elif not result.checksum_valid:
                    assert response.error is not None
                    response.error.CopyFrom(
                        ocr_pb2.ErrorInfo(
                            type=ocr_pb2.ERROR_TYPE_INVALID_ACCESS_KEY,
                            message="Invalid checksum",
                            details="Extracted key failed Módulo 11 validation",
                        )
                    )

            logger.info(
                "ExtractAccessKey completed",
                request_id=request_id,
                success=result.success,
                method=result.method.value,
                confidence=result.confidence,
                processing_time_ms=processing_time,
            )

            return response

        except Exception as e:
            logger.error(
                "ExtractAccessKey failed",
                request_id=request_id,
                error=type(e).__name__,
            )
            return self._error_response(
                ocr_pb2.ERROR_TYPE_INTERNAL,
                "Internal processing error",
                str(e),
                start_time,
            )

    def ValidateAccessKey(
        self,
        request: ocr_pb2.ValidateAccessKeyRequest,
        context: grpc.ServicerContext,
    ) -> ocr_pb2.ValidateAccessKeyResponse:
        """Validate an access key."""
        logger.info("Processing ValidateAccessKey request", key_length=len(request.access_key))

        try:
            result = validate_access_key(request.access_key)

            response = ocr_pb2.ValidateAccessKeyResponse(
                valid=result.is_valid,
            )

            if result.components:
                assert response.extracted_fields is not None
                response.extracted_fields.CopyFrom(
                    ocr_pb2.ExtractedFields(
                        cnpj=getattr(result.components, 'cnpj', '') or '',
                        number=getattr(result.components, 'number', '') or '',
                        series=getattr(result.components, 'series', '') or '',
                        issue_date=getattr(result.components, 'year_month', '') or '',
                        model=getattr(result.components, 'model', '') or '',
                        state_code=getattr(result.components, 'uf', '') or '',
                    )
                )

            if not result.is_valid:
                response.error_message = result.error or "Invalid access key"

            return response

        except Exception as e:
            logger.error("ValidateAccessKey failed", error=type(e).__name__)
            return ocr_pb2.ValidateAccessKeyResponse(
                valid=False,
                error_message=str(e),
            )

    def HealthCheck(
        self,
        request: ocr_pb2.HealthCheckRequest,
        context: grpc.ServicerContext,
    ) -> ocr_pb2.HealthCheckResponse:
        """Return health status."""
        try:
            tesseract_ok = self.ocr_engine.is_available()

            # Check pyzbar availability
            try:
                from ..core.qr_reader import check_pyzbar_available
                zbar_ok = check_pyzbar_available()
            except Exception:
                zbar_ok = False

            # Determine overall status
            if tesseract_ok and zbar_ok:
                status = ocr_pb2.HealthCheckResponse.STATUS_HEALTHY
            elif tesseract_ok or zbar_ok:
                status = ocr_pb2.HealthCheckResponse.STATUS_DEGRADED
            else:
                status = ocr_pb2.HealthCheckResponse.STATUS_UNHEALTHY

            return ocr_pb2.HealthCheckResponse(
                status=status,
                version=self._version,
                components={
                    "tesseract": tesseract_ok,
                    "zbar": zbar_ok,
                },
            )

        except Exception as e:
            logger.error("HealthCheck failed", error=type(e).__name__)
            return ocr_pb2.HealthCheckResponse(
                status=ocr_pb2.HealthCheckResponse.STATUS_UNHEALTHY,
                version=self._version,
                components={},
            )

    def _error_response(
        self,
        error_type: int,
        message: str,
        details: str,
        start_time: float,
    ) -> ocr_pb2.ExtractAccessKeyResponse:
        """Create an error response."""
        return ocr_pb2.ExtractAccessKeyResponse(
            success=False,
            access_key="",
            method_used=ocr_pb2.EXTRACTION_METHOD_UNSPECIFIED,
            confidence=0.0,
            requires_review=True,
            processing_time_ms=int((time.time() - start_time) * 1000),
            error=ocr_pb2.ErrorInfo(
                type=error_type,
                message=message,
                details=details,
            ),
        )


def create_server(port: int = 50050, max_workers: int = 10) -> grpc.Server:
    """Create and configure the gRPC server."""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))

    # Add servicer
    servicer = OCRServiceServicer()
    ocr_pb2_grpc.add_OCRServiceServicer_to_server(servicer, server)

    # Configure server
    server.add_insecure_port(f"[::]:{port}")

    logger.info("gRPC server created", port=port, max_workers=max_workers)

    return server
