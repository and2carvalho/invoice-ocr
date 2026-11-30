"""
Multi-pass OCR processor for improved extraction accuracy.

This module implements a sophisticated multi-pass approach that:
1. Tries multiple preprocessing configurations
2. Uses different OCR settings for each pass
3. Combines results using ensemble voting
4. Provides detailed quality metrics
5. Early exit when first N passes find nothing (avoids wasting 120s+)
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np
import structlog

from ..extraction.access_key import AccessKeyExtractor, ExtractedKey
from ..extraction.validator import validate_access_key

logger = structlog.get_logger()


class PreprocessingStrategy(Enum):
    """Different preprocessing strategies for OCR."""
    STANDARD = "standard"
    HIGH_CONTRAST = "high_contrast"
    ADAPTIVE_THRESHOLD = "adaptive_threshold"
    OTSU_THRESHOLD = "otsu_threshold"
    MORPHOLOGICAL = "morphological"
    SHARPENED = "sharpened"


@dataclass
class OCRPassConfig:
    """Configuration for a single OCR pass."""
    name: str
    preprocessing: PreprocessingStrategy
    tesseract_psm: int = 6  # Page segmentation mode
    tesseract_oem: int = 3  # OCR Engine mode
    scale_factor: float = 1.0
    denoise_strength: int = 10
    contrast_clip: float = 2.0


@dataclass
class PassResult:
    """Result from a single OCR pass."""
    config_name: str
    text: str
    text_length: int
    candidates: list[ExtractedKey]
    best_key: str | None
    confidence: float
    checksum_valid: bool
    preprocessing_time_ms: int
    ocr_time_ms: int


@dataclass
class MultiPassResult:
    """Combined result from all OCR passes."""
    success: bool
    best_key: str | None
    confidence: float
    checksum_valid: bool
    consensus_score: float  # How many passes agreed on this key
    total_passes: int
    successful_passes: int
    pass_results: list[PassResult] = field(default_factory=list)
    quality_metrics: dict[str, float] = field(default_factory=dict)
    requires_manual_review: bool = False
    review_reason: str | None = None


class MultiPassOCRProcessor:
    """
    Multi-pass OCR processor that tries multiple configurations
    to maximize extraction accuracy.
    """

    # Default pass configurations optimized for Brazilian invoices
    DEFAULT_CONFIGS = [
        OCRPassConfig(
            name="standard",
            preprocessing=PreprocessingStrategy.STANDARD,
            tesseract_psm=6,
            scale_factor=1.0,
            denoise_strength=10,
            contrast_clip=2.0,
        ),
        OCRPassConfig(
            name="high_contrast",
            preprocessing=PreprocessingStrategy.HIGH_CONTRAST,
            tesseract_psm=6,
            scale_factor=1.5,
            denoise_strength=5,
            contrast_clip=3.0,
        ),
        OCRPassConfig(
            name="adaptive_threshold",
            preprocessing=PreprocessingStrategy.ADAPTIVE_THRESHOLD,
            tesseract_psm=6,
            scale_factor=1.2,
            denoise_strength=7,
            contrast_clip=2.0,
        ),
        OCRPassConfig(
            name="otsu_binary",
            preprocessing=PreprocessingStrategy.OTSU_THRESHOLD,
            tesseract_psm=6,
            scale_factor=1.0,
            denoise_strength=10,
            contrast_clip=2.0,
        ),
        OCRPassConfig(
            name="morphological",
            preprocessing=PreprocessingStrategy.MORPHOLOGICAL,
            tesseract_psm=4,  # Assume single column
            scale_factor=1.3,
            denoise_strength=8,
            contrast_clip=2.5,
        ),
        OCRPassConfig(
            name="sharpened",
            preprocessing=PreprocessingStrategy.SHARPENED,
            tesseract_psm=6,
            scale_factor=1.0,
            denoise_strength=5,
            contrast_clip=2.0,
        ),
    ]

    def __init__(
        self,
        ocr_function: Callable[[np.ndarray, int], str],
        configs: list[OCRPassConfig] | None = None,
        extractor: AccessKeyExtractor | None = None,
        early_exit_after: int = 2,
    ):
        """
        Initialize the multi-pass processor.

        Args:
            ocr_function: Function that takes (image, psm) and returns OCR text
            configs: List of pass configurations (uses defaults if None)
            extractor: AccessKeyExtractor instance (creates new if None)
            early_exit_after: Abort after N passes if zero candidates found
        """
        self.ocr_function = ocr_function
        self.configs = configs or self.DEFAULT_CONFIGS
        self.extractor = extractor or AccessKeyExtractor()
        self.early_exit_after = early_exit_after

    def process(self, image: np.ndarray) -> MultiPassResult:
        """
        Process image with multiple OCR passes.

        Args:
            image: Input image as numpy array (BGR format)

        Returns:
            MultiPassResult with combined results from all passes
        """
        import time

        pass_results: list[PassResult] = []
        all_keys: dict[str, list[tuple[str, float]]] = {}  # key -> [(config_name, confidence)]

        # Calculate quality metrics first
        quality_metrics = self._calculate_quality_metrics(image)

        # Run each pass
        for config in self.configs:
            start_preprocess = time.time()

            # Preprocess image
            processed = self._preprocess_image(image, config)

            preprocess_time = int((time.time() - start_preprocess) * 1000)
            start_ocr = time.time()

            # Run OCR
            try:
                text = self.ocr_function(processed, config.tesseract_psm)
            except Exception:
                text = ""

            ocr_time = int((time.time() - start_ocr) * 1000)

            # Extract keys
            result = self.extractor.extract(text)

            # Get best valid key from this pass
            best_key = None
            confidence = 0.0
            checksum_valid = False

            if result.candidates:
                valid_candidates = [c for c in result.candidates if c.checksum_valid]
                if valid_candidates:
                    best = valid_candidates[0]
                    best_key = best.value
                    confidence = best.confidence
                    checksum_valid = True

                    # Track this key
                    if best_key not in all_keys:
                        all_keys[best_key] = []
                    all_keys[best_key].append((config.name, confidence))

            pass_results.append(PassResult(
                config_name=config.name,
                text=text,
                text_length=len(text),
                candidates=result.candidates,
                best_key=best_key,
                confidence=confidence,
                checksum_valid=checksum_valid,
                preprocessing_time_ms=preprocess_time,
                ocr_time_ms=ocr_time,
            ))

            # Early exit: if first N passes found zero candidates, skip remaining
            if len(pass_results) >= self.early_exit_after and not all_keys:
                any_candidates = any(pr.candidates for pr in pass_results)
                if not any_candidates:
                    logger.info(
                        "Early exit: no candidates after first passes",
                        passes_run=len(pass_results),
                    )
                    break

        # Determine the best key using consensus
        best_key, consensus_score, final_confidence = self._select_best_key(all_keys, pass_results)

        # Determine if manual review is needed
        requires_review, review_reason = self._check_manual_review(
            best_key, consensus_score, quality_metrics, pass_results
        )

        successful_passes = len([p for p in pass_results if p.checksum_valid])

        return MultiPassResult(
            success=best_key is not None and not requires_review,
            best_key=best_key,
            confidence=final_confidence,
            checksum_valid=best_key is not None,
            consensus_score=consensus_score,
            total_passes=len(pass_results),
            successful_passes=successful_passes,
            pass_results=pass_results,
            quality_metrics=quality_metrics,
            requires_manual_review=requires_review,
            review_reason=review_reason,
        )

    def _preprocess_image(self, image: np.ndarray, config: OCRPassConfig) -> np.ndarray:
        """Apply preprocessing based on configuration."""
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Scale if needed
        if config.scale_factor != 1.0:
            h, w = gray.shape[:2]
            new_w = int(w * config.scale_factor)
            new_h = int(h * config.scale_factor)
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        # Minimum size enforcement
        h, w = gray.shape[:2]
        if max(h, w) < 1000:
            scale = 1000 / max(h, w)
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        # Denoise
        if config.denoise_strength > 0:
            gray = cv2.fastNlMeansDenoising(
                gray, None,
                h=config.denoise_strength,
                templateWindowSize=7,
                searchWindowSize=21
            )

        # Apply preprocessing strategy
        if config.preprocessing == PreprocessingStrategy.STANDARD:
            # CLAHE contrast enhancement
            clahe = cv2.createCLAHE(
                clipLimit=config.contrast_clip,
                tileGridSize=(8, 8)
            )
            processed = clahe.apply(gray)

        elif config.preprocessing == PreprocessingStrategy.HIGH_CONTRAST:
            # Aggressive CLAHE
            clahe = cv2.createCLAHE(
                clipLimit=config.contrast_clip,
                tileGridSize=(4, 4)
            )
            processed = clahe.apply(gray)
            # Additional histogram equalization
            processed = cv2.equalizeHist(processed)

        elif config.preprocessing == PreprocessingStrategy.ADAPTIVE_THRESHOLD:
            # Adaptive thresholding
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            processed = cv2.adaptiveThreshold(
                enhanced, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                blockSize=11,
                C=2
            )

        elif config.preprocessing == PreprocessingStrategy.OTSU_THRESHOLD:
            # Otsu's binarization
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            _, processed = cv2.threshold(
                enhanced, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

        elif config.preprocessing == PreprocessingStrategy.MORPHOLOGICAL:
            # Morphological operations
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            # Closing to fill gaps
            kernel = np.ones((2, 2), np.uint8)
            processed = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)
            # Opening to remove noise
            processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel)

        elif config.preprocessing == PreprocessingStrategy.SHARPENED:
            # Unsharp masking for sharpening
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            gaussian = cv2.GaussianBlur(enhanced, (0, 0), 3)
            processed = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)

        else:
            processed = gray

        return processed

    def _calculate_quality_metrics(self, image: np.ndarray) -> dict[str, float]:
        """Calculate image quality metrics."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Blur score (Laplacian variance)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        blur_score = min(laplacian_var / 500.0, 1.0)  # Normalize

        # Contrast score
        contrast = gray.std() / 128.0  # Normalize to 0-1 range
        contrast_score = min(contrast, 1.0)

        # Brightness score (penalize too dark or too bright)
        mean_brightness = gray.mean() / 255.0
        if mean_brightness < 0.2:
            brightness_score = mean_brightness / 0.2
        elif mean_brightness > 0.8:
            brightness_score = (1.0 - mean_brightness) / 0.2
        else:
            brightness_score = 1.0

        # Noise score (based on local variance)
        local_std = cv2.blur(gray.astype(np.float32), (3, 3))
        noise_level = np.mean(np.abs(gray.astype(np.float32) - local_std)) / 128.0
        noise_score = max(0, 1.0 - noise_level * 2)

        # Overall quality score
        overall = (blur_score * 0.3 + contrast_score * 0.3 +
                   brightness_score * 0.2 + noise_score * 0.2)

        return {
            "blur_score": round(float(blur_score), 3),
            "contrast_score": round(float(contrast_score), 3),
            "brightness_score": round(float(brightness_score), 3),
            "noise_score": round(float(noise_score), 3),
            "overall_score": round(float(overall), 3),
        }

    def _select_best_key(
        self,
        all_keys: dict[str, list[tuple[str, float]]],
        pass_results: list[PassResult],
    ) -> tuple[str | None, float, float]:
        """
        Select the best key using consensus voting.

        Returns:
            Tuple of (best_key, consensus_score, confidence)
        """
        if not all_keys:
            return None, 0.0, 0.0

        # Score each key by:
        # 1. Number of passes that found it
        # 2. Average confidence across passes
        # 3. Validation components (UF, model)
        scored_keys: list[tuple[str, float]] = []

        for key, appearances in all_keys.items():
            num_passes = len(appearances)
            avg_confidence = sum(conf for _, conf in appearances) / num_passes

            # Bonus for structural validity
            validation = validate_access_key(key)
            structure_bonus = 0.0
            if validation.is_valid:
                if validation.components:
                    # Valid UF
                    if hasattr(validation.components, "uf_name") and validation.components.uf_name != "Unknown":
                        structure_bonus += 0.2
                    # Valid model
                    if hasattr(validation.components, "model") and validation.components.model in ("55", "65"):
                        structure_bonus += 0.2

            # Combined score
            consensus = num_passes / len(self.configs)
            score = (consensus * 0.4) + (avg_confidence * 0.4) + (structure_bonus * 0.2)

            scored_keys.append((key, score))

        # Sort by score
        scored_keys.sort(key=lambda x: -x[1])

        best_key = scored_keys[0][0]
        best_score = scored_keys[0][1]

        # Calculate consensus score (what fraction of passes found this key)
        appearances = all_keys.get(best_key, [])
        consensus_score = len(appearances) / len(self.configs)

        # Calculate final confidence
        avg_confidence = sum(conf for _, conf in appearances) / len(appearances) if appearances else 0

        return best_key, consensus_score, max(avg_confidence, best_score)

    def _check_manual_review(
        self,
        best_key: str | None,
        consensus_score: float,
        quality_metrics: dict[str, float],
        pass_results: list[PassResult],
    ) -> tuple[bool, str | None]:
        """
        Determine if manual review is needed.

        Uses a more sophisticated approach that considers:
        - Consensus score
        - Structural validity (UF, model)
        - Image quality
        - Number of successful passes

        Returns:
            Tuple of (requires_review, reason)
        """
        # No valid key found
        if best_key is None:
            if quality_metrics.get("overall_score", 0) < 0.3:
                return True, "Imagem de baixa qualidade - sem chave detectada"
            return True, "Nenhuma chave de acesso válida encontrada"

        # Check structural validity of the best key
        validation = validate_access_key(best_key)
        has_valid_uf = False
        has_valid_model = False

        if validation.components:
            uf_name = getattr(validation.components, 'uf_name', 'Unknown')
            model = getattr(validation.components, 'model', '')
            has_valid_uf = uf_name != 'Unknown'
            has_valid_model = model in ('55', '65')

        # If key has valid structure (UF + model), be more lenient with consensus
        structure_valid = has_valid_uf and has_valid_model

        # Count successful passes
        successful_passes = [p for p in pass_results if p.checksum_valid]
        num_successful = len(successful_passes)

        # Very low quality image - always flag
        if quality_metrics.get("overall_score", 0) < 0.2:
            return True, "Qualidade de imagem muito baixa"

        # High consensus (>50%) and valid structure - accept
        if consensus_score >= 0.5 and structure_valid:
            return False, None

        # Medium consensus (30-50%) with valid structure and multiple passes - accept
        if consensus_score >= 0.3 and structure_valid and num_successful >= 2:
            return False, None

        # Low consensus (<30%) but structure is valid and at least 2 passes agree
        if consensus_score >= 0.17 and structure_valid and num_successful >= 2:
            # Check if the best key appears in at least 2 passes
            keys_count: dict[str, int] = {}
            for p in successful_passes:
                if p.best_key:
                    keys_count[p.best_key] = keys_count.get(p.best_key, 0) + 1
            if keys_count.get(best_key, 0) >= 2:
                return False, None  # At least 2 passes found the same valid key

        # Very low consensus with valid structure - flag but include key
        if consensus_score < 0.17:
            if structure_valid:
                return True, "Baixa concordância - chave pode estar correta, verificar"
            return True, "Baixa concordância entre passagens OCR"

        # Single pass succeeded
        if num_successful == 1:
            conf = successful_passes[0].confidence if successful_passes else 0
            if structure_valid and conf >= 0.7:
                return False, None  # Single pass but high confidence + valid structure
            return True, "Apenas uma passagem OCR bem-sucedida - verificar"

        # Multiple different valid keys found
        valid_keys = {p.best_key for p in pass_results if p.best_key}
        if len(valid_keys) > 3:
            return True, "Múltiplas chaves diferentes detectadas - verificar"

        # Default: accept if structure is valid
        if structure_valid:
            return False, None

        return True, "Estrutura da chave não reconhecida - verificar"
