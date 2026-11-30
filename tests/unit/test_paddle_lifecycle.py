"""No real invoice or model required: lifecycle and cleanup regression tests."""
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from src.core.hybrid_extractor import HybridExtractor
from src.core.paddle_ocr_engine import PaddleOCREngine


def test_empty_prediction_removes_temporary_file():
    engine = PaddleOCREngine()
    engine._available = True
    predictor = MagicMock()
    seen = []

    def predict(path):
        assert Path(path).is_file()
        seen.append(Path(path))
        return []

    predictor.predict.side_effect = predict
    engine._ocr = predictor
    result = engine.extract(np.zeros((120, 160, 3), dtype=np.uint8))
    assert result["success"] is False
    assert len(seen) == 1
    assert not seen[0].exists()
    assert not seen[0].parent.exists()


def test_prediction_exception_removes_temporary_file():
    engine = PaddleOCREngine()
    engine._available = True
    predictor = MagicMock()
    seen = []

    def predict(path):
        seen.append(Path(path))
        raise RuntimeError("sensitive diagnostic")

    predictor.predict.side_effect = predict
    engine._ocr = predictor
    result = engine.extract(np.zeros((120, 160, 3), dtype=np.uint8))
    assert result["error"] == "RuntimeError"
    assert not seen[0].parent.exists()


def test_failed_model_load_is_observable(monkeypatch):
    engine = PaddleOCREngine()
    engine._available = True
    monkeypatch.setattr(engine, "_ensure_loaded", MagicMock(side_effect=RuntimeError))
    result = engine.extract(np.zeros((120, 160, 3), dtype=np.uint8))
    assert result["success"] is False
    assert result["error"] == "RuntimeError"


def test_hybrid_records_unavailable_paddle():
    extractor = HybridExtractor(lambda image, psm: "", use_qr=False, use_paddle=True)
    engine = PaddleOCREngine()
    engine._available = False
    extractor._paddle_engine = engine
    result = extractor.process(np.zeros((120, 160, 3), dtype=np.uint8))
    assert result.paddle_attempted
    assert not result.paddle_success
    assert result.paddle_error == "PaddleUnavailable"
