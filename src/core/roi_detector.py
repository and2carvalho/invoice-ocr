"""
ROI (Region of Interest) detector for access key text.

Locates the "Chave de Acesso" region in invoice images before running
full-image OCR. This dramatically reduces processing time and improves
accuracy by focusing OCR on the relevant area.
"""

import cv2
import numpy as np
import structlog

logger = structlog.get_logger()

# Keywords that appear near the access key on Brazilian invoices
ACCESS_KEY_KEYWORDS = {"chave", "acesso", "consulte"}


class ROIDetector:
    """Detects the access key text region in invoice images."""

    def __init__(self, timeout: int = 8):
        """
        Args:
            timeout: Max seconds for the quick Tesseract scan
        """
        self.timeout = timeout

    def detect_access_key_region(self, image: np.ndarray) -> np.ndarray | None:
        """
        Find the region containing the access key text.

        Searches for keywords like "Chave", "Acesso", "Consulte" and returns
        a cropped region extending below the keyword (where the 44-digit key
        is printed).

        Args:
            image: Grayscale or BGR image

        Returns:
            Cropped image region containing the access key, or None
        """
        try:
            import pytesseract
        except ImportError:
            return None

        # Ensure grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        h, w = gray.shape

        try:
            # Quick sparse text detection to find keyword positions
            data = pytesseract.image_to_data(
                gray,
                lang="por",
                config="--psm 11 --oem 3",
                output_type=pytesseract.Output.DICT,
                timeout=self.timeout,
            )
        except Exception:
            logger.debug("ROI detection: Tesseract scan failed")
            return None

        # Search for access key keywords
        keyword_y = None
        keyword_h = None

        for i, word in enumerate(data["text"]):
            if not word:
                continue
            word_lower = word.lower().strip()
            if word_lower in ACCESS_KEY_KEYWORDS:
                y = data["top"][i]
                word_h = data["height"][i]
                # Use the first keyword found (typically "Consulte" or "Chave")
                if keyword_y is None or y > keyword_y:
                    keyword_y = y
                    keyword_h = word_h

        if keyword_y is None or keyword_h is None:
            logger.debug("ROI detection: no access key keywords found")
            return None

        # The 44-digit key is printed below the keyword text
        # Extend downward by ~6x the text height to capture 2-3 lines of digits
        roi_top = max(0, keyword_y - keyword_h)
        roi_bottom = min(h, keyword_y + keyword_h * 7)

        # Use full width with small margins
        roi_left = int(w * 0.02)
        roi_right = int(w * 0.98)

        roi = gray[roi_top:roi_bottom, roi_left:roi_right]

        # Validate ROI size — too small means bad detection
        if roi.shape[0] < 20 or roi.shape[1] < 50:
            return None

        logger.info(
            "ROI detected",
            keyword_y=keyword_y,
            roi_shape=roi.shape,
            original_shape=(h, w),
        )

        return roi
