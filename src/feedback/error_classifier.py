"""Error classification and user feedback generation."""

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ErrorCode(str, Enum):
    """Error codes for OCR processing failures."""

    IMAGE_TOO_BLURRY = "IMAGE_TOO_BLURRY"
    LOW_CONTRAST = "LOW_CONTRAST"
    IMAGE_TOO_DARK = "IMAGE_TOO_DARK"
    IMAGE_TOO_BRIGHT = "IMAGE_TOO_BRIGHT"
    NO_TEXT_DETECTED = "NO_TEXT_DETECTED"
    PARTIAL_KEY_DETECTED = "PARTIAL_KEY_DETECTED"
    INVALID_CHECKSUM = "INVALID_CHECKSUM"
    MULTIPLE_KEYS_DETECTED = "MULTIPLE_KEYS_DETECTED"
    EXTRACTION_FAILED = "EXTRACTION_FAILED"
    IMAGE_TOO_SMALL = "IMAGE_TOO_SMALL"
    IMAGE_TOO_LARGE = "IMAGE_TOO_LARGE"
    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    PROCESSING_TIMEOUT = "PROCESSING_TIMEOUT"


@dataclass
class ErrorDetails:
    """Detailed error information."""

    code: ErrorCode
    message: str
    suggestions: list[str]
    details: dict[str, Any] | None = None


# Error catalog with user-friendly messages and suggestions
ERROR_CATALOG: dict[ErrorCode, ErrorDetails] = {
    ErrorCode.IMAGE_TOO_BLURRY: ErrorDetails(
        code=ErrorCode.IMAGE_TOO_BLURRY,
        message="A imagem está muito borrada",
        suggestions=[
            "Mantenha a câmera estável ao tirar a foto",
            "Certifique-se de que a nota está em foco",
            "Evite movimentar a câmera ou a nota durante a captura",
        ],
    ),
    ErrorCode.LOW_CONTRAST: ErrorDetails(
        code=ErrorCode.LOW_CONTRAST,
        message="O contraste da imagem está muito baixo",
        suggestions=[
            "Tire a foto em ambiente bem iluminado",
            "Evite fotografar contra a luz",
            "Use flash se necessário",
        ],
    ),
    ErrorCode.IMAGE_TOO_DARK: ErrorDetails(
        code=ErrorCode.IMAGE_TOO_DARK,
        message="A imagem está muito escura",
        suggestions=[
            "Aumente a iluminação do ambiente",
            "Use a lanterna do celular para iluminar a nota",
            "Evite sombras sobre a nota fiscal",
        ],
    ),
    ErrorCode.IMAGE_TOO_BRIGHT: ErrorDetails(
        code=ErrorCode.IMAGE_TOO_BRIGHT,
        message="A imagem está superexposta",
        suggestions=[
            "Reduza a iluminação ou mude o ângulo",
            "Evite reflexos diretos de luzes",
            "Desative o flash se estiver muito próximo",
        ],
    ),
    ErrorCode.NO_TEXT_DETECTED: ErrorDetails(
        code=ErrorCode.NO_TEXT_DETECTED,
        message="Nenhum texto foi detectado na imagem",
        suggestions=[
            "Verifique se a imagem contém a nota fiscal",
            "Aproxime a câmera para capturar o texto",
            "Certifique-se de que a nota está legível a olho nu",
        ],
    ),
    ErrorCode.PARTIAL_KEY_DETECTED: ErrorDetails(
        code=ErrorCode.PARTIAL_KEY_DETECTED,
        message="A chave de acesso foi parcialmente detectada",
        suggestions=[
            "Enquadre toda a área da chave de acesso",
            "Evite cortar partes da nota fiscal",
            "Tente capturar a área do QR Code também",
        ],
    ),
    ErrorCode.INVALID_CHECKSUM: ErrorDetails(
        code=ErrorCode.INVALID_CHECKSUM,
        message="A chave detectada possui dígito verificador inválido",
        suggestions=[
            "Alguns dígitos podem não ter sido lidos corretamente",
            "Tente tirar uma foto mais nítida",
            "Se possível, insira a chave manualmente",
        ],
    ),
    ErrorCode.MULTIPLE_KEYS_DETECTED: ErrorDetails(
        code=ErrorCode.MULTIPLE_KEYS_DETECTED,
        message="Múltiplas chaves foram detectadas na imagem",
        suggestions=[
            "Fotografe apenas uma nota fiscal por vez",
            "Enquadre apenas a área da chave de acesso",
        ],
    ),
    ErrorCode.EXTRACTION_FAILED: ErrorDetails(
        code=ErrorCode.EXTRACTION_FAILED,
        message="Não foi possível extrair a chave de acesso",
        suggestions=[
            "Tente novamente com melhor iluminação",
            "Enquadre apenas a área da chave de acesso",
            "Se persistir, insira a chave manualmente",
        ],
    ),
    ErrorCode.IMAGE_TOO_SMALL: ErrorDetails(
        code=ErrorCode.IMAGE_TOO_SMALL,
        message="A imagem é muito pequena",
        suggestions=[
            "Use uma imagem com resolução maior",
            "Aproxime a câmera da nota fiscal",
            "Evite cortar muito a imagem",
        ],
    ),
    ErrorCode.IMAGE_TOO_LARGE: ErrorDetails(
        code=ErrorCode.IMAGE_TOO_LARGE,
        message="A imagem excede o tamanho máximo permitido",
        suggestions=[
            "Reduza a resolução da imagem",
            "O tamanho máximo permitido é 10MB",
        ],
    ),
    ErrorCode.UNSUPPORTED_FORMAT: ErrorDetails(
        code=ErrorCode.UNSUPPORTED_FORMAT,
        message="Formato de imagem não suportado",
        suggestions=[
            "Use imagens nos formatos PNG, JPG, JPEG ou WebP",
            "Converta a imagem para um formato suportado",
        ],
    ),
    ErrorCode.PROCESSING_TIMEOUT: ErrorDetails(
        code=ErrorCode.PROCESSING_TIMEOUT,
        message="O processamento excedeu o tempo limite",
        suggestions=[
            "Tente novamente com uma imagem menor",
            "Reduza a resolução da imagem",
        ],
    ),
}


@dataclass
class QualityAssessment:
    """Image quality assessment results."""

    score: float
    blur_score: float
    contrast_score: float
    brightness_score: float
    noise_score: float
    issues: list[str]


@dataclass
class OcrResult:
    """OCR processing result."""

    text_detected: bool
    text: str
    confidence: float


@dataclass
class ExtractionResultInfo:
    """Information about extraction result for error classification."""

    success: bool
    key: str | None
    checksum_valid: bool
    partial_key: str | None
    candidates_count: int
    confidence: float


class ErrorClassifier:
    """
    Classifies processing errors and generates user-friendly feedback.

    Uses quality assessment, OCR results, and extraction results to
    determine the most appropriate error message and suggestions.
    """

    def classify(
        self,
        quality: QualityAssessment | None = None,
        ocr_result: OcrResult | None = None,
        extraction_result: ExtractionResultInfo | None = None,
    ) -> ErrorDetails:
        """
        Classify the error based on processing results.

        Prioritizes errors by severity and relevance.

        Args:
            quality: Image quality assessment (if available)
            ocr_result: OCR processing result (if available)
            extraction_result: Key extraction result (if available)

        Returns:
            ErrorDetails with code, message, and suggestions
        """
        # Priority 1: Image quality issues
        if quality:
            quality_error = self._classify_quality_error(quality)
            if quality_error:
                return quality_error

        # Priority 2: No text detected
        if ocr_result and not ocr_result.text_detected:
            return ERROR_CATALOG[ErrorCode.NO_TEXT_DETECTED]

        # Priority 3: Extraction issues
        if extraction_result:
            extraction_error = self._classify_extraction_error(extraction_result)
            if extraction_error:
                return extraction_error

        # Default error
        return ERROR_CATALOG[ErrorCode.EXTRACTION_FAILED]

    def _classify_quality_error(
        self, quality: QualityAssessment
    ) -> ErrorDetails | None:
        """Classify error based on image quality."""
        # Check for specific quality issues
        if quality.blur_score < 0.3:
            return self._with_details(
                ErrorCode.IMAGE_TOO_BLURRY,
                {"blur_score": quality.blur_score},
            )

        if quality.contrast_score < 0.3:
            return self._with_details(
                ErrorCode.LOW_CONTRAST,
                {"contrast_score": quality.contrast_score},
            )

        if quality.brightness_score < 0.2:
            return self._with_details(
                ErrorCode.IMAGE_TOO_DARK,
                {"brightness_score": quality.brightness_score},
            )

        if quality.brightness_score > 0.9:
            return self._with_details(
                ErrorCode.IMAGE_TOO_BRIGHT,
                {"brightness_score": quality.brightness_score},
            )

        # General low quality
        if quality.score < 0.3:
            return self._with_details(
                ErrorCode.IMAGE_TOO_BLURRY,
                {"quality_score": quality.score, "issues": quality.issues},
            )

        return None

    def _classify_extraction_error(
        self, result: ExtractionResultInfo
    ) -> ErrorDetails | None:
        """Classify error based on extraction result."""
        # Partial key detected
        if result.partial_key:
            return self._with_details(
                ErrorCode.PARTIAL_KEY_DETECTED,
                {"partial_key": result.partial_key, "confidence": result.confidence},
            )

        # Key found but invalid checksum
        if result.key and not result.checksum_valid:
            return self._with_details(
                ErrorCode.INVALID_CHECKSUM,
                {"key": result.key, "confidence": result.confidence},
            )

        # Multiple candidates with similar confidence
        if result.candidates_count > 1:
            return self._with_details(
                ErrorCode.MULTIPLE_KEYS_DETECTED,
                {"candidates_count": result.candidates_count},
            )

        return None

    def _with_details(
        self, code: ErrorCode, details: dict[str, Any]
    ) -> ErrorDetails:
        """Create error details with additional context."""
        base = ERROR_CATALOG[code]
        return ErrorDetails(
            code=base.code,
            message=base.message,
            suggestions=base.suggestions,
            details=details,
        )

    def get_error(self, code: ErrorCode) -> ErrorDetails:
        """Get error details by code."""
        return ERROR_CATALOG.get(code, ERROR_CATALOG[ErrorCode.EXTRACTION_FAILED])
