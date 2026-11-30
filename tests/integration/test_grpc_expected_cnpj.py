"""B5 P2 (sprint-4): in-process gRPC servicer test for expected_cnpj wiring.

Validates that ExtractAccessKey(request) reads ExtractionOptions.expected_cnpj
and forwards it to HybridExtractor.process(expected_cnpj=...). Avoids spinning
up a real gRPC server — drives the servicer in-process with a mocked extractor.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from src.core.hybrid_extractor import ExtractionMethod, HybridExtractionResult
from src.grpc import ocr_pb2
from src.grpc.servicer import OCRServiceServicer

from src.extraction.validator import calculate_check_digit

SYNTHETIC_BASE = ("35" + "2503" + "0" * 13 + "1" + "55" + "001" + "000000123" + "1" + "23456789")
KEY_VALID = SYNTHETIC_BASE + str(calculate_check_digit(SYNTHETIC_BASE))
CNPJ_OF_KEY = KEY_VALID[6:20]


@pytest.fixture
def jpg_bytes() -> bytes:
    img = np.full((400, 800, 3), 200, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


@pytest.fixture
def servicer_with_spy() -> tuple[OCRServiceServicer, MagicMock]:
    """Build a servicer whose extractor.process is replaced by a spy."""
    s = OCRServiceServicer()
    spy = MagicMock()
    spy.return_value = HybridExtractionResult(
        success=True,
        access_key=KEY_VALID,
        method=ExtractionMethod.OCR,
        confidence=0.9,
        checksum_valid=True,
        uf="35", uf_name="SP", model="55", model_name="NF-e",
        cnpj=CNPJ_OF_KEY,
        processing_time_ms=12,
        requires_review=False,
        review_reason=None,
        blur_score=0.7, contrast_score=0.7, image_quality=0.7,
    )
    s.extractor.process = spy
    return s, spy


def test_no_expected_cnpj_passes_none_to_extractor(servicer_with_spy, jpg_bytes):
    s, spy = servicer_with_spy
    req = ocr_pb2.ExtractAccessKeyRequest(
        image=jpg_bytes,
        options=ocr_pb2.ExtractionOptions(),  # default empty
    )
    resp = s.ExtractAccessKey(req, context=MagicMock())
    assert resp.success is True
    assert spy.called
    _, kwargs = spy.call_args
    assert kwargs["expected_cnpj"] is None


def test_expected_cnpj_in_options_forwarded(servicer_with_spy, jpg_bytes):
    s, spy = servicer_with_spy
    req = ocr_pb2.ExtractAccessKeyRequest(
        image=jpg_bytes,
        options=ocr_pb2.ExtractionOptions(expected_cnpj=CNPJ_OF_KEY),
    )
    resp = s.ExtractAccessKey(req, context=MagicMock())
    assert resp.success is True
    _, kwargs = spy.call_args
    assert kwargs["expected_cnpj"] == CNPJ_OF_KEY


def test_whitespace_only_expected_cnpj_treated_as_none(servicer_with_spy, jpg_bytes):
    s, spy = servicer_with_spy
    req = ocr_pb2.ExtractAccessKeyRequest(
        image=jpg_bytes,
        options=ocr_pb2.ExtractionOptions(expected_cnpj="   "),
    )
    s.ExtractAccessKey(req, context=MagicMock())
    _, kwargs = spy.call_args
    assert kwargs["expected_cnpj"] is None


def test_mismatching_cnpj_surfaces_review_reason(servicer_with_spy, jpg_bytes):
    """When extractor returns requires_review=True, suggestions[] carries the reason."""
    s, spy = servicer_with_spy
    spy.return_value = HybridExtractionResult(
        success=False,
        access_key=KEY_VALID,
        method=ExtractionMethod.OCR,
        confidence=0.9,
        checksum_valid=True,
        cnpj=CNPJ_OF_KEY,
        requires_review=True,
        review_reason="CNPJ da chave extraída não corresponde ao estabelecimento esperado",
        processing_time_ms=15,
        blur_score=0.7, contrast_score=0.7, image_quality=0.7,
    )
    req = ocr_pb2.ExtractAccessKeyRequest(
        image=jpg_bytes,
        options=ocr_pb2.ExtractionOptions(expected_cnpj=("0" * 13 + "2")),
    )
    resp = s.ExtractAccessKey(req, context=MagicMock())
    assert resp.success is False
    assert resp.requires_review is True
    assert any("CNPJ" in s for s in resp.suggestions)
