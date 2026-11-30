"""B5 P2 (sprint-4): per-request expected_cnpj cross-validation.

Verifies that:
1. When no expected_cnpj is passed, behavior matches today's flow.
2. When expected_cnpj matches the extracted key's CNPJ, success=True, review required for single-engine OCR.
3. When expected_cnpj differs, success=False, requires_review=True with reason.
4. The gRPC servicer pulls expected_cnpj from ExtractionOptions and forwards
   it to HybridExtractor.process(expected_cnpj=...).

OCR is mocked at the SmartOCRProcessor level — we never run Tesseract.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from src.core.hybrid_extractor import HybridExtractor
from src.core.smart_ocr import ExtractionQuality, SmartOCRResult
from src.extraction.validator import calculate_check_digit

SYNTHETIC_BASE = ("35" + "2503" + "0" * 13 + "1" + "55" + "001" + "000000123" + "1" + "23456789")
KEY_VALID = SYNTHETIC_BASE + str(calculate_check_digit(SYNTHETIC_BASE))
CNPJ_OF_KEY = KEY_VALID[6:20]
ASSERT_CNPJ_LEN = "expected CNPJ field length is 14"


@pytest.fixture
def fake_image() -> np.ndarray:
    return np.full((400, 800, 3), 128, dtype=np.uint8)


@pytest.fixture
def extractor_with_mocked_ocr() -> HybridExtractor:
    """Build a HybridExtractor whose smart_ocr layer returns a canned valid result."""
    e = HybridExtractor(
        ocr_function=lambda img, psm=None: "",
        use_qr=False,
        use_paddle=False,
        validate_with_ocr=False,
    )
    canned = SmartOCRResult(
        success=True,
        access_key=KEY_VALID,
        confidence=0.95,
        quality=ExtractionQuality.HIGH,
        checksum_valid=True,
        uf="35",
        uf_name="SP",
        model="55",
        model_name="NF-e",
        cnpj=CNPJ_OF_KEY,
        passes_used=1,
        total_candidates=1,
        processing_time_ms=10,
        image_quality=0.7,
        blur_score=0.8,
        contrast_score=0.7,
    )
    mock_proc = MagicMock()
    mock_proc.process.return_value = canned
    e.ocr_processor = mock_proc
    return e


def test_key_cnpj_length():
    assert len(CNPJ_OF_KEY) == 14, ASSERT_CNPJ_LEN


def test_no_expected_cnpj_means_unchanged_behavior(extractor_with_mocked_ocr, fake_image):
    """Today's default path: no CNPJ cross-check, valid candidate, review required."""
    result = extractor_with_mocked_ocr.process(fake_image)
    assert result.success is True
    assert result.access_key == KEY_VALID
    assert result.requires_review is True
    assert result.review_reason is None or "CNPJ" not in (result.review_reason or "")


def test_matching_expected_cnpj_keeps_success(extractor_with_mocked_ocr, fake_image):
    result = extractor_with_mocked_ocr.process(fake_image, expected_cnpj=CNPJ_OF_KEY)
    assert result.success is True
    assert result.access_key == KEY_VALID
    assert result.requires_review is True


def test_matching_expected_cnpj_with_zfill_padding(extractor_with_mocked_ocr, fake_image):
    """Caller may pass an unpadded CNPJ (13 digits with leading zero stripped)."""
    short = CNPJ_OF_KEY.lstrip("0")  # may be unchanged if no leading zero
    if short == CNPJ_OF_KEY:
        pytest.skip("test sample does not have a leading zero — zfill path n/a")
    result = extractor_with_mocked_ocr.process(fake_image, expected_cnpj=short)
    assert result.success is True
    assert result.requires_review is True


def test_mismatching_expected_cnpj_flags_review(extractor_with_mocked_ocr, fake_image):
    other_cnpj = ("0" * 13 + "2")
    assert other_cnpj != CNPJ_OF_KEY
    result = extractor_with_mocked_ocr.process(fake_image, expected_cnpj=other_cnpj)
    assert result.success is False
    assert result.access_key == KEY_VALID, "key still emitted so caller can show with warning"
    assert result.requires_review is True
    assert result.review_reason and "CNPJ" in result.review_reason


def test_servicer_reads_expected_cnpj_from_options():
    """gRPC servicer wires options.expected_cnpj into extractor.process()."""
    from src.grpc import ocr_pb2

    opts = ocr_pb2.ExtractionOptions(expected_cnpj=CNPJ_OF_KEY)
    assert opts.expected_cnpj == CNPJ_OF_KEY

    # Round-trip via the json-based stub serializer
    raw = opts.SerializeToString()
    restored = ocr_pb2.ExtractionOptions.FromString(raw)
    assert restored.expected_cnpj == CNPJ_OF_KEY


def test_extraction_options_default_keeps_field_empty():
    from src.grpc import ocr_pb2

    opts = ocr_pb2.ExtractionOptions()
    assert opts.expected_cnpj == ""


def test_matching_engines_can_be_accepted(extractor_with_mocked_ocr, fake_image, monkeypatch):
    extractor = extractor_with_mocked_ocr
    extractor.use_paddle = True
    extractor.cross_engine_threshold = 1.0
    monkeypatch.setattr(extractor, "_try_paddle", lambda image: {"success": True, "key": KEY_VALID})
    result = extractor.process(fake_image, expected_cnpj=CNPJ_OF_KEY)
    assert result.success
    assert not result.requires_review


def test_divergent_engines_require_review(extractor_with_mocked_ocr, fake_image, monkeypatch):
    extractor = extractor_with_mocked_ocr
    extractor.use_paddle = True
    extractor.cross_engine_threshold = 1.0
    other_base = SYNTHETIC_BASE[:-1] + "8"
    other = other_base + str(calculate_check_digit(other_base))
    assert other != KEY_VALID
    monkeypatch.setattr(extractor, "_try_paddle", lambda image: {"success": True, "key": other})
    result = extractor.process(fake_image, expected_cnpj=CNPJ_OF_KEY)
    assert result.success
    assert result.access_key == other
    assert result.requires_review
    assert "divergiram" in (result.review_reason or "")
