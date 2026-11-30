"""
QR Code reader for Brazilian invoice access keys.

Brazilian NF-e/NFC-e invoices contain a QR code that encodes the access key
and additional information. The QR code URL format is:
- NFC-e: https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p=<access_key>|...
- NF-e: https://www.nfe.fazenda.gov.br/portal/consultaDANFE.aspx?chNFe=<access_key>

This module extracts the 44-digit access key from QR codes in invoice images.

Phase 1: pyzbar with 4 rotations + fast preprocessing (original, grayscale)
Phase 2: pyzbar with 4 rotations + heavy preprocessing (scale, contrast, binary)
Phase 3: QReader (YOLOv8) detection + crop + aggressive pyzbar retry
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
import structlog

try:
    from pyzbar import pyzbar
    from pyzbar.pyzbar import ZBarSymbol
    PYZBAR_AVAILABLE = True
except ImportError:
    PYZBAR_AVAILABLE = False

try:
    from qreader import QReader
    QREADER_AVAILABLE = True
except ImportError:
    QREADER_AVAILABLE = False

logger = structlog.get_logger()


@dataclass
class QRReadResult:
    """Result from QR code reading."""
    success: bool
    access_key: str | None
    raw_data: str | None
    qr_count: int  # Number of QR codes found in image
    method: str  # Method used to extract key
    error: str | None = None


class DecodedQR(Protocol):
    data: bytes


class QRCodeReader:
    """
    Reads QR codes from invoice images and extracts access keys.

    The reader tries multiple preprocessing strategies to maximize
    QR code detection success rate.
    """

    # Regex patterns to extract 44-digit access key from QR data
    ACCESS_KEY_PATTERNS = [
        # Direct 44 digits
        re.compile(r'[pP]=(\d{44})'),  # NFC-e: ?p=<key>|...
        re.compile(r'chNFe=(\d{44})'),  # NF-e: ?chNFe=<key>
        re.compile(r'^\d{44}$'),  # Just the key
        re.compile(r'(\d{44})'),  # Any 44-digit sequence
    ]

    def __init__(self) -> None:
        """Initialize the QR code reader."""
        if not PYZBAR_AVAILABLE:
            raise ImportError(
                "pyzbar is required for QR code reading. "
                "Install it with: pip install pyzbar"
            )
        self._qreader: QReader | None = None

    def read(self, image: np.ndarray) -> QRReadResult:
        """
        Read QR codes from image and extract access key.

        Tries 4 rotations (0, 90, 180, 270) with fast strategies first,
        then falls back to heavier preprocessing if needed.
        Finally tries QReader (YOLOv8) as last resort.

        Args:
            image: Input image as numpy array (BGR format)

        Returns:
            QRReadResult with extraction details
        """
        # Phase 1: Try all 4 rotations with fast strategies (original + grayscale)
        rotations = [
            ("0deg", None),
            ("90deg", cv2.ROTATE_90_CLOCKWISE),
            ("180deg", cv2.ROTATE_180),
            ("270deg", cv2.ROTATE_90_COUNTERCLOCKWISE),
        ]

        all_qr_data: list[str] = []

        fast_strategies: list[tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
            ("original", lambda img: img), ("grayscale", self._to_grayscale)
        ]
        for rot_name, rot_code in rotations:
            rotated = image if rot_code is None else cv2.rotate(image, rot_code)

            for prep_name, preprocess in fast_strategies:
                result = self._try_decode(preprocess(rotated), f"{rot_name}_{prep_name}", all_qr_data)
                if result:
                    return result

        # Phase 2: Heavier preprocessing on all rotations
        heavy_strategies: list[tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
            ("scaled_1.5x", lambda img: self._scale(img, 1.5)),
            ("enhanced", self._enhance_contrast),
            ("binary", self._binary_threshold),
            ("scaled_2x", lambda img: self._scale(img, 2.0)),
            ("adaptive", self._adaptive_threshold),
            ("scaled_0.5x", lambda img: self._scale(img, 0.5)),
            ("enhanced_scaled", lambda img: self._scale(self._enhance_contrast(img), 1.5)),
        ]

        for rot_name, rot_code in rotations:
            rotated = image if rot_code is None else cv2.rotate(image, rot_code)

            for prep_name, preprocess in heavy_strategies:
                result = self._try_decode(preprocess(rotated), f"{rot_name}_{prep_name}", all_qr_data)
                if result:
                    return result

        # Phase 3: QReader (YOLOv8) detection + crop + aggressive pyzbar retry
        if QREADER_AVAILABLE:
            qreader_result = self._try_qreader(image, all_qr_data)
            if qreader_result:
                return qreader_result

        # No valid access key found
        if all_qr_data:
            return QRReadResult(
                success=False,
                access_key=None,
                raw_data=all_qr_data[0] if all_qr_data else None,
                qr_count=len(all_qr_data),
                method="qr_none",
                error="QR code found but no valid access key extracted",
            )

        return QRReadResult(
            success=False,
            access_key=None,
            raw_data=None,
            qr_count=0,
            method="qr_none",
            error="No QR code detected in image",
        )

    def _try_qreader(self, image: np.ndarray, all_qr_data: list[str]) -> QRReadResult | None:
        """
        Phase 3: Use QReader (YOLOv8) to detect QR, then crop and retry pyzbar.

        QReader uses a neural network that is much better at detecting QR codes
        in challenging conditions (blur, perspective, partial occlusion).
        """
        try:
            # Lazy init — model loads on first use (~24MB)
            if self._qreader is None:
                self._qreader = QReader()

            # Step 1: Try QReader's own decode (uses multiple decoders internally)
            decoded = self._qreader.detect_and_decode(image=image)
            for data in decoded:
                if data:
                    access_key = self._extract_access_key(data)
                    if access_key:
                        return QRReadResult(
                            success=True,
                            access_key=access_key,
                            raw_data=data,
                            qr_count=len(decoded),
                            method="qr_qreader_decode",
                        )
                    all_qr_data.append(data)

            # Step 2: Use YOLO detection bbox + crop + aggressive pyzbar
            detections = self._qreader.detect(image=image)
            if not detections:
                return None

            logger.info("QReader YOLO detected QR codes", count=len(detections))

            for det in detections:
                bbox = det["bbox_xyxy"]
                confidence = det["confidence"]

                if confidence < 0.3:
                    continue

                # Crop QR region with margin
                x1, y1, x2, y2 = [int(v) for v in bbox]
                margin_x = int((x2 - x1) * 0.15)
                margin_y = int((y2 - y1) * 0.15)

                h, w = image.shape[:2]
                x1m = max(0, x1 - margin_x)
                y1m = max(0, y1 - margin_y)
                x2m = min(w, x2 + margin_x)
                y2m = min(h, y2 + margin_y)

                roi = image[y1m:y2m, x1m:x2m]
                if roi.size == 0:
                    continue

                # Convert to grayscale
                if len(roi.shape) == 3:
                    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                else:
                    roi_gray = roi

                # Try aggressive preprocessing on cropped QR region
                result = self._try_aggressive_qr_decode(roi_gray, all_qr_data)
                if result:
                    return result

        except Exception as e:
            logger.warning("QReader failed", error_type=type(e).__name__)

        return None

    def _try_aggressive_qr_decode(
        self, roi_gray: np.ndarray, all_qr_data: list[str]
    ) -> QRReadResult | None:
        """
        Try aggressive preprocessing + pyzbar on a cropped QR region.

        Applies multiple strategies: upscale, CLAHE, binary thresholds,
        morphological cleanup, denoising.
        """
        strategies: list[tuple[str, np.ndarray]] = []

        # Upscale 3x for better module resolution
        upscaled = cv2.resize(roi_gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(upscaled, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=(255,))

        strategies.append(("upscaled_3x", padded))

        # CLAHE enhanced
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(padded)
        strategies.append(("clahe", enhanced))

        # Otsu binary
        _, otsu = cv2.threshold(padded, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        strategies.append(("otsu", otsu))

        # Denoise + Otsu
        denoised = cv2.fastNlMeansDenoising(padded, h=12)
        _, denoised_bin = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        strategies.append(("denoised_otsu", denoised_bin))

        # Morphological cleanup on binary
        kernel = np.ones((3, 3), np.uint8)
        morph = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel)
        morph = cv2.morphologyEx(morph, cv2.MORPH_OPEN, kernel)
        strategies.append(("morphological", morph))

        # Adaptive threshold
        adaptive = cv2.adaptiveThreshold(
            padded, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 5
        )
        strategies.append(("adaptive", adaptive))

        # Sharpen
        sharp_kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        sharpened = cv2.filter2D(padded, -1, sharp_kernel)
        strategies.append(("sharpened", sharpened))

        # Fixed thresholds
        for thresh in [100, 120, 140, 160]:
            _, fixed = cv2.threshold(padded, thresh, 255, cv2.THRESH_BINARY)
            strategies.append((f"thresh_{thresh}", fixed))

        for name, processed in strategies:
            result = self._try_decode(processed, f"qreader_crop_{name}", all_qr_data)
            if result:
                return result

        return None

    def _try_decode(self, processed: np.ndarray, method_name: str, all_qr_data: list[str]) -> QRReadResult | None:
        """Try to decode QR and extract access key. Returns result or None."""
        qr_codes = self._decode_qr(processed)
        if qr_codes:
            for qr in qr_codes:
                raw_data = qr.data.decode('utf-8', errors='ignore')
                access_key = self._extract_access_key(raw_data)
                if access_key:
                    return QRReadResult(
                        success=True,
                        access_key=access_key,
                        raw_data=raw_data,
                        qr_count=len(qr_codes),
                        method=f"qr_{method_name}",
                    )
                all_qr_data.append(raw_data)
        return None

    def _decode_qr(self, image: np.ndarray) -> list[DecodedQR]:
        """Decode QR codes from image using pyzbar."""
        # Ensure image is in correct format
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Decode only QR codes (not other barcodes)
        try:
            return list(pyzbar.decode(gray, symbols=[ZBarSymbol.QRCODE]))
        except Exception:
            return []

    def _extract_access_key(self, data: str) -> str | None:
        """Extract 44-digit access key from QR code data."""
        if not data:
            return None

        # Try each pattern
        for pattern in self.ACCESS_KEY_PATTERNS:
            match = pattern.search(data)
            if match:
                # Get the access key (group 1 if exists, else full match)
                key = match.group(1) if pattern.groups else match.group(0)
                if len(key) == 44 and key.isdigit():
                    return key

        return None

    def _to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Convert to grayscale."""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Enhance contrast using CLAHE."""
        gray = self._to_grayscale(image)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def _binary_threshold(self, image: np.ndarray) -> np.ndarray:
        """Apply binary threshold."""
        gray = self._to_grayscale(image)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    def _adaptive_threshold(self, image: np.ndarray) -> np.ndarray:
        """Apply adaptive threshold."""
        gray = self._to_grayscale(image)
        return cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,
            C=2
        )

    def _scale(self, image: np.ndarray, factor: float) -> np.ndarray:
        """Scale image by given factor."""
        interpolation = cv2.INTER_CUBIC if factor > 1 else cv2.INTER_AREA
        return cv2.resize(image, None, fx=factor, fy=factor, interpolation=interpolation)


def check_pyzbar_available() -> bool:
    """Check if pyzbar is available for QR code reading."""
    return PYZBAR_AVAILABLE


def check_qreader_available() -> bool:
    """Check if QReader (YOLOv8) is available."""
    return QREADER_AVAILABLE
