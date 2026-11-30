"""Aggressive preprocessing for PaddleOCR — sprint-3 B1.E1.

Hough-based deskew: detects dominant text-line angle from binarized image
and rotates the image to horizontal. PaddleOCR detection is sensitive to
skew (>2deg fragments the 44-digit key across multiple boxes); this
correction reduces fragmentation before predict().
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def _estimate_skew_angle(gray: np.ndarray, max_angle_deg: float = 20.0) -> float | None:
    """Estimate dominant skew angle in degrees using Hough line transform.

    Returns None if no reliable lines are found.
    """
    h, w = gray.shape[:2]
    if h < 100 or w < 100:
        return None

    edges = cv2.Canny(gray, 60, 180, apertureSize=3)
    min_line_len = max(60, w // 8)
    max_line_gap = max(8, w // 80)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 360,
        threshold=80,
        minLineLength=min_line_len,
        maxLineGap=max_line_gap,
    )
    if lines is None:
        return None

    angles: list[float] = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = x2 - x1, y2 - y1
        if dx == 0:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        if ang > 90:
            ang -= 180
        elif ang < -90:
            ang += 180
        if abs(ang) <= max_angle_deg:
            angles.append(ang)

    if len(angles) < 5:
        return None

    return float(np.median(angles))


def _rotate_keep_size(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate around image center, expanding canvas to avoid cropping."""
    h, w = image.shape[:2]
    center = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)

    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    return cv2.warpAffine(
        image,
        M,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def deskew_for_paddle(image: np.ndarray, min_correction_deg: float = 0.5) -> tuple[np.ndarray, float]:
    """Detect skew and rotate the image when correction is meaningful.

    Args:
        image: BGR or grayscale input.
        min_correction_deg: skip rotation when |angle| below this threshold.

    Returns:
        (possibly-rotated image, applied angle in degrees — 0.0 if untouched).
    """
    if image is None or image.size == 0:
        return image, 0.0

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    angle = _estimate_skew_angle(gray)
    if angle is None or abs(angle) < min_correction_deg:
        return image, 0.0

    rotated = _rotate_keep_size(image, angle)
    return rotated, angle
