"""Image preprocessing pipeline for OCR optimization."""

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class QualityAssessment:
    """Image quality assessment results."""

    score: float
    blur_score: float
    contrast_score: float
    brightness_score: float
    noise_score: float
    needs_binarization: bool
    issues: list[str] = field(default_factory=list)


@dataclass
class PreprocessingOptions:
    """Options for the preprocessing pipeline."""

    auto_rotate: bool = True
    enhance_contrast: bool = True
    denoise: bool = True
    normalize_size: bool = True
    target_dpi: int = 300
    min_dimension: int = 800
    max_dimension: int = 4000


@dataclass
class ProcessedImage:
    """Result of image preprocessing."""

    image: np.ndarray
    quality: QualityAssessment
    steps_applied: list[str]
    processable: bool
    rejection_reason: str | None = None
    original_size: tuple[int, int] = (0, 0)
    final_size: tuple[int, int] = (0, 0)


class ImagePreprocessor:
    """
    Image preprocessing pipeline optimized for OCR of Brazilian invoices.

    Applies a series of transformations to improve OCR accuracy:
    - Rotation correction (deskew)
    - Size normalization
    - Grayscale conversion
    - Noise reduction
    - Contrast enhancement
    - Adaptive binarization
    """

    def __init__(self, min_quality_score: float = 0.3) -> None:
        """
        Initialize the preprocessor.

        Args:
            min_quality_score: Minimum quality score to consider image processable
        """
        self.min_quality_score = min_quality_score

    def process(
        self, image: np.ndarray, options: PreprocessingOptions | None = None
    ) -> ProcessedImage:
        """
        Apply preprocessing pipeline to the image.

        Args:
            image: Input image as numpy array (BGR or grayscale)
            options: Preprocessing options

        Returns:
            ProcessedImage with preprocessed image and metadata
        """
        if options is None:
            options = PreprocessingOptions()

        steps_applied: list[str] = []
        original_size = (image.shape[1], image.shape[0])

        # 1. Assess initial quality
        quality = self.assess_quality(image)

        if quality.score < self.min_quality_score:
            return ProcessedImage(
                image=image,
                quality=quality,
                steps_applied=[],
                processable=False,
                rejection_reason="quality_too_low",
                original_size=original_size,
                final_size=original_size,
            )

        # 2. Convert to grayscale if needed
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            steps_applied.append("grayscale_conversion")

        # 3. Normalize size
        if options.normalize_size:
            image, resized = self._normalize_size(
                image, options.min_dimension, options.max_dimension
            )
            if resized:
                steps_applied.append("size_normalization")

        # 4. Rotation correction (deskew)
        if options.auto_rotate:
            image, rotated = self._correct_rotation(image)
            if rotated:
                steps_applied.append("rotation_correction")

        # 5. Noise reduction
        if options.denoise:
            image = self._denoise(image)
            steps_applied.append("noise_reduction")

        # 6. Contrast enhancement
        if options.enhance_contrast:
            image = self._enhance_contrast(image)
            steps_applied.append("contrast_enhancement")

        # 7. Adaptive binarization (if needed)
        if quality.needs_binarization:
            image = self._adaptive_binarize(image)
            steps_applied.append("adaptive_binarization")

        # 8. Final quality assessment
        final_quality = self.assess_quality(image)
        final_size = (image.shape[1], image.shape[0])

        return ProcessedImage(
            image=image,
            quality=final_quality,
            steps_applied=steps_applied,
            processable=final_quality.score >= self.min_quality_score,
            original_size=original_size,
            final_size=final_size,
        )

    def assess_quality(self, image: np.ndarray) -> QualityAssessment:
        """
        Assess image quality for OCR processing.

        Evaluates:
        - Blur (Laplacian variance)
        - Contrast (standard deviation)
        - Brightness (mean intensity)
        - Noise (estimated via gradient analysis)

        Args:
            image: Input image

        Returns:
            QualityAssessment with scores and issues
        """
        # Convert to grayscale for analysis if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Calculate metrics
        blur_score = self._detect_blur(gray)
        contrast_score = self._measure_contrast(gray)
        brightness_score = self._measure_brightness(gray)
        noise_score = self._estimate_noise(gray)

        # Identify issues
        issues: list[str] = []
        if blur_score < 0.3:
            issues.append("blurry")
        if contrast_score < 0.3:
            issues.append("low_contrast")
        if brightness_score < 0.2:
            issues.append("too_dark")
        if brightness_score > 0.9:
            issues.append("too_bright")
        if noise_score < 0.5:
            issues.append("noisy")

        # Calculate overall score (weighted average)
        overall_score = (
            blur_score * 0.35
            + contrast_score * 0.30
            + brightness_score * 0.15
            + noise_score * 0.20
        )

        return QualityAssessment(
            score=overall_score,
            blur_score=blur_score,
            contrast_score=contrast_score,
            brightness_score=brightness_score,
            noise_score=noise_score,
            needs_binarization=contrast_score < 0.5,
            issues=issues,
        )

    def _detect_blur(self, gray: np.ndarray) -> float:
        """
        Detect blur using Laplacian variance.

        Higher variance = sharper image.
        """
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = laplacian.var()

        # Normalize to 0-1 (empirical thresholds)
        # < 100: very blurry, > 500: sharp
        score = min(variance / 500.0, 1.0)
        return float(max(score, 0.0))

    def _measure_contrast(self, gray: np.ndarray) -> float:
        """
        Measure contrast using standard deviation.

        Higher std = more contrast.
        """
        std = gray.std()

        # Normalize to 0-1 (empirical thresholds)
        # < 30: low contrast, > 70: good contrast
        score = min(std / 70.0, 1.0)
        return float(max(score, 0.0))

    def _measure_brightness(self, gray: np.ndarray) -> float:
        """
        Measure brightness as normalized mean intensity.

        Returns value between 0 (dark) and 1 (bright).
        """
        mean = gray.mean()
        return float(mean / 255.0)

    def _estimate_noise(self, gray: np.ndarray) -> float:
        """
        Estimate noise level using gradient analysis.

        Lower noise = higher score.
        """
        # Use Sobel to detect edges
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

        # Calculate gradient magnitude
        gradient = np.sqrt(sobelx**2 + sobely**2)

        # High gradient variance can indicate noise
        gradient_std = gradient.std()

        # Normalize (empirical: high std = noisy)
        # < 20: clean, > 50: noisy
        score = 1.0 - min(gradient_std / 50.0, 1.0)
        return float(max(score, 0.0))

    def _normalize_size(
        self, image: np.ndarray, min_dim: int, max_dim: int
    ) -> tuple[np.ndarray, bool]:
        """
        Normalize image size to optimal range for OCR.

        Args:
            image: Input image
            min_dim: Minimum dimension
            max_dim: Maximum dimension

        Returns:
            (processed_image, was_resized)
        """
        h, w = image.shape[:2]
        current_max = max(h, w)
        current_min = min(h, w)

        if current_max <= max_dim and current_min >= min_dim:
            return image, False

        # Calculate scale factor
        if current_max > max_dim:
            scale = max_dim / current_max
        elif current_min < min_dim:
            scale = min_dim / current_min
        else:
            return image, False

        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        return resized, True

    def _correct_rotation(self, image: np.ndarray) -> tuple[np.ndarray, bool]:
        """
        Correct image rotation (deskew).

        Uses Hough line transform to detect dominant angle.

        Returns:
            (corrected_image, was_rotated)
        """
        # Detect edges
        edges = cv2.Canny(image, 50, 150, apertureSize=3)

        # Detect lines
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=100, minLineLength=100, maxLineGap=10
        )

        if lines is None or len(lines) == 0:
            return image, False

        # Calculate angles of all lines
        angles: list[float] = []

        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            angle = float(
                np.degrees(np.arctan2(y2 - y1, x2 - x1))
            )
            angles.append(angle)

        # Get median angle (more robust than mean)
        median_angle = float(np.median(angles))

        # Only rotate if angle is significant
        if abs(median_angle) < 0.5:
            return image, False

        # Limit rotation to small angles
        if abs(median_angle) > 10:
            return image, False

        # Rotate image
        h, w = image.shape[:2]
        center = (w // 2, h // 2)

        matrix = cv2.getRotationMatrix2D(
            center, median_angle, 1.0
        )

        rotated = cv2.warpAffine(
            image,
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

        return rotated, True

    def _denoise(self, image: np.ndarray) -> np.ndarray:
        """
        Apply noise reduction.

        Uses Non-local Means Denoising which is effective for document images.
        """
        return cv2.fastNlMeansDenoising(image, None, h=10, templateWindowSize=7, searchWindowSize=21)

    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization).

        CLAHE is better than regular histogram equalization for documents
        as it prevents over-amplification of noise.
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)

    def _adaptive_binarize(self, image: np.ndarray) -> np.ndarray:
        """
        Apply adaptive binarization.

        Uses Gaussian adaptive thresholding which works well for documents
        with varying illumination.
        """
        return cv2.adaptiveThreshold(
            image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,
            C=2,
        )
