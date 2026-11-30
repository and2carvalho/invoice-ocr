"""Pytest configuration and fixtures."""

import base64
import io
from collections.abc import Generator

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.extraction.validator import calculate_check_digit
from src.main import app


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """Create a test client for the FastAPI app."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_access_key() -> str:
    """Generate a valid access key for testing."""
    base = ("35" + "2503" + "0" * 13 + "1" + "55" + "001" + "000000123" + "1" + "23456789")
    dv = calculate_check_digit(base)
    return base + str(dv)


@pytest.fixture
def sample_image_base64() -> str:
    """Create a simple test image encoded as base64."""
    # Create a simple white image with some text
    img = Image.new("RGB", (800, 600), color="white")

    # Save to bytes
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)

    # Encode to base64
    return base64.b64encode(buffer.read()).decode("utf-8")


@pytest.fixture
def sample_image_with_text_base64() -> str:
    """Create a test image with text (for OCR testing)."""
    # Create image with PIL
    img = Image.new("RGB", (800, 200), color="white")

    # Note: In real tests, we'd draw text on the image
    # For now, return a simple image
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)

    return base64.b64encode(buffer.read()).decode("utf-8")


@pytest.fixture
def invoice_image_base64(valid_access_key: str) -> str:
    """
    Create a mock invoice image with access key.

    Note: This is a simplified version. In production tests,
    use real invoice images.
    """
    # For now, just return a simple image
    # Real tests should use actual invoice images
    img = Image.new("RGB", (1200, 1600), color="white")

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)

    return base64.b64encode(buffer.read()).decode("utf-8")


@pytest.fixture
def numpy_image() -> np.ndarray:
    """Create a numpy array image for preprocessing tests."""
    # Create a grayscale image with some patterns
    img = np.zeros((600, 800), dtype=np.uint8)

    # Add some structure
    img[100:500, 100:700] = 200  # Light rectangle
    img[200:400, 200:600] = 50  # Dark rectangle inside

    return img


@pytest.fixture
def blurry_image() -> np.ndarray:
    """Create a blurry image for quality assessment tests."""
    import cv2

    # Create image with text-like patterns
    img = np.zeros((600, 800), dtype=np.uint8)
    img[100:500, 100:700] = 200

    # Apply heavy blur
    blurry = cv2.GaussianBlur(img, (31, 31), 0)

    return blurry


@pytest.fixture
def low_contrast_image() -> np.ndarray:
    """Create a low contrast image for quality assessment tests."""
    # Very low dynamic range
    img = np.full((600, 800), 128, dtype=np.uint8)
    img[100:500, 100:700] = 135  # Very subtle difference

    return img


@pytest.fixture
def dark_image() -> np.ndarray:
    """Create a dark image for quality assessment tests."""
    img = np.full((600, 800), 30, dtype=np.uint8)
    return img


@pytest.fixture
def bright_image() -> np.ndarray:
    """Create an overexposed image for quality assessment tests."""
    img = np.full((600, 800), 250, dtype=np.uint8)
    return img
