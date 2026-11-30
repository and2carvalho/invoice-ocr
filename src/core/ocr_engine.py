"""OCR engine abstraction using Tesseract."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import structlog

logger = structlog.get_logger()


@dataclass
class OcrBox:
    """Bounding box for detected text."""

    points: list[list[float]]  # 4 corner points
    text: str
    confidence: float


@dataclass
class OcrResult:
    """Result from OCR processing."""

    text: str
    boxes: list[OcrBox] = field(default_factory=list)
    confidence: float = 0.0
    text_detected: bool = False
    raw_output: object | None = None
    timed_out: bool = False


class OcrEngine(ABC):
    """Abstract base class for OCR engines."""

    @abstractmethod
    def process(self, image: np.ndarray) -> OcrResult:
        """
        Process an image and extract text.

        Args:
            image: Input image as numpy array

        Returns:
            OcrResult with extracted text and metadata
        """
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the OCR engine is available."""
        pass


class TesseractOcrEngine(OcrEngine):
    """Tesseract OCR implementation."""

    def __init__(self, lang: str = "por", timeout: int = 15) -> None:
        """
        Initialize Tesseract engine.

        Args:
            lang: Language code (por for Portuguese)
            timeout: Max seconds per Tesseract call
        """
        self.lang = lang
        self.timeout = timeout
        self._initialized = False

    def _initialize(self) -> None:
        """Check Tesseract availability."""
        if self._initialized:
            return

        try:
            import pytesseract

            pytesseract.get_tesseract_version()
            self._initialized = True
        except Exception as e:
            raise RuntimeError(
                "Tesseract not installed or not found in PATH. "
                "Install with: brew install tesseract tesseract-lang (macOS) "
                "or apt-get install tesseract-ocr tesseract-ocr-por (Linux)"
            ) from e

    def process(self, image: np.ndarray) -> OcrResult:
        """
        Process image using Tesseract.

        Args:
            image: Input image as numpy array

        Returns:
            OcrResult with extracted text
        """
        self._initialize()

        try:
            import pytesseract

            # Run OCR with timeout
            text = pytesseract.image_to_string(
                image, lang=self.lang, timeout=self.timeout
            )

            # Get detailed data for boxes
            data = pytesseract.image_to_data(
                image, lang=self.lang,
                output_type=pytesseract.Output.DICT,
                timeout=self.timeout,
            )

            # Extract boxes
            boxes: list[OcrBox] = []
            confidences: list[float] = []

            n_boxes = len(data["text"])
            for i in range(n_boxes):
                if int(data["conf"][i]) > 0:
                    x, y, w, h = (
                        data["left"][i],
                        data["top"][i],
                        data["width"][i],
                        data["height"][i],
                    )
                    points = [
                        [x, y],
                        [x + w, y],
                        [x + w, y + h],
                        [x, y + h],
                    ]
                    conf = float(data["conf"][i]) / 100.0
                    boxes.append(
                        OcrBox(
                            points=points,
                            text=data["text"][i],
                            confidence=conf,
                        )
                    )
                    confidences.append(conf)

            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

            return OcrResult(
                text=text.strip(),
                boxes=boxes,
                confidence=avg_confidence,
                text_detected=bool(text.strip()),
                raw_output=data,
            )

        except RuntimeError as e:
            if "timeout" in str(e).lower() or "Tesseract" in str(e):
                logger.warning("Tesseract timeout", timeout=self.timeout)
                return OcrResult(
                    text="",
                    text_detected=False,
                    confidence=0.0,
                    raw_output=f"timeout after {self.timeout}s",
                    timed_out=True,
                )
            return OcrResult(
                text="",
                text_detected=False,
                confidence=0.0,
                raw_output=str(e),
            )

        except Exception as e:
            return OcrResult(
                text="",
                text_detected=False,
                confidence=0.0,
                raw_output=str(e),
            )

    def is_available(self) -> bool:
        """Check if Tesseract is available."""
        try:
            self._initialize()
            return True
        except Exception:
            return False


def create_ocr_engine(
    engine_type: str = "tesseract",
    lang: str = "por",
    timeout: int = 15,
    use_gpu: bool = False,  # Kept for API compatibility, ignored
) -> OcrEngine:
    """
    Factory function to create OCR engine.

    Args:
        engine_type: Type of engine (only "tesseract" supported)
        lang: Language code (por for Portuguese)
        timeout: Max seconds per Tesseract call
        use_gpu: Ignored (kept for API compatibility)

    Returns:
        OcrEngine instance
    """
    if engine_type == "tesseract":
        return TesseractOcrEngine(lang=lang, timeout=timeout)
    else:
        # Default to tesseract for any unknown type
        return TesseractOcrEngine(lang=lang, timeout=timeout)
