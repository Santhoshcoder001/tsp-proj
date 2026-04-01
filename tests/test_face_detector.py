"""Tests for face_detector module."""

import numpy as np
import pytest

from app.core.face_detector import FaceDetector


class TestFaceDetector:
    """Unit tests for FaceDetector."""

    def test_detect_returns_list(self):
        """detect() should return a list (possibly empty) for any image."""
        detector = FaceDetector(method="hog")
        # Blank image — no faces expected
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        result = detector.detect(blank)
        assert isinstance(result, list)

    def test_detect_largest_returns_none_for_blank(self):
        """detect_largest() should return None when no face is found."""
        detector = FaceDetector(method="hog")
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        result = detector.detect_largest(blank)
        assert result is None

    def test_to_bbox_format(self):
        """to_bbox() should return (x, y, w, h) tuple."""
        import dlib

        rect = dlib.rectangle(10, 20, 110, 220)
        bbox = FaceDetector.to_bbox(rect)
        assert bbox == (10, 20, 100, 200)
