"""Tests for face_matcher module."""

import numpy as np
import pytest

from app.core.face_matcher import FaceMatcher


class TestFaceMatcher:
    """Unit tests for FaceMatcher."""

    def _random_encoding(self, seed: int = 0) -> np.ndarray:
        rng = np.random.RandomState(seed)
        vec = rng.randn(128)
        return vec / np.linalg.norm(vec)

    def test_match_empty_gallery_returns_none(self):
        """match() should return (None, inf) for an empty gallery."""
        matcher = FaceMatcher()
        query = self._random_encoding(42)
        student_id, dist = matcher.match(query)
        assert student_id is None
        assert dist == float("inf")

    def test_match_identical_encoding(self):
        """match() should return distance 0 for an identical encoding."""
        enc = self._random_encoding(1)
        matcher = FaceMatcher(known_encodings={"STU001": enc}, threshold=0.6)
        student_id, dist = matcher.match(enc)
        assert student_id == "STU001"
        assert dist == pytest.approx(0.0, abs=1e-9)

    def test_match_within_threshold(self):
        """match() should find a match when distance < threshold."""
        enc = self._random_encoding(1)
        noisy = enc + np.random.RandomState(2).randn(128) * 0.01
        matcher = FaceMatcher(known_encodings={"STU001": enc}, threshold=0.6)
        student_id, dist = matcher.match(noisy)
        assert student_id == "STU001"
        assert dist < 0.6

    def test_match_beyond_threshold_returns_none(self):
        """match() should return None when all distances exceed threshold."""
        enc = self._random_encoding(1)
        far = self._random_encoding(99)
        matcher = FaceMatcher(known_encodings={"STU001": enc}, threshold=0.01)
        student_id, dist = matcher.match(far)
        assert student_id is None

    def test_register_adds_to_gallery(self):
        """register() should add an encoding that can later be matched."""
        matcher = FaceMatcher(threshold=0.6)
        enc = self._random_encoding(5)
        matcher.register("STU005", enc)
        student_id, dist = matcher.match(enc)
        assert student_id == "STU005"

    def test_cosine_metric(self):
        """match() with cosine metric should work correctly."""
        enc = self._random_encoding(1)
        matcher = FaceMatcher(
            known_encodings={"STU001": enc},
            threshold=0.5,
            metric="cosine",
        )
        student_id, dist = matcher.match(enc)
        assert student_id == "STU001"
        assert dist == pytest.approx(0.0, abs=1e-9)

    def test_match_top_k(self):
        """match_top_k() should return sorted list of (id, dist) tuples."""
        matcher = FaceMatcher(threshold=1.0)
        for i in range(5):
            matcher.register(f"STU{i:03d}", self._random_encoding(i))

        query = self._random_encoding(0)
        results = matcher.match_top_k(query, k=3)
        assert len(results) == 3
        # First result should be the exact match
        assert results[0][0] == "STU000"
        # Distances should be sorted ascending
        assert results[0][1] <= results[1][1] <= results[2][1]
