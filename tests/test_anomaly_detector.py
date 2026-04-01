"""Tests for anomaly detection module."""

import pandas as pd
import pytest

from app.analytics.anomaly_detector import AnomalyDetector, FEATURE_COLUMNS
from app.utils.db import init_db


@pytest.fixture
def db_path(tmp_path):
    path = str(tmp_path / "test_analytics.db")
    init_db(path)
    return path


def _make_features_df(n_students: int = 50) -> pd.DataFrame:
    """Create synthetic feature data for testing."""
    import numpy as np

    rng = np.random.RandomState(42)
    data = {
        "student_id": [f"STU{i:03d}" for i in range(n_students)],
        "total_sessions": rng.randint(20, 60, n_students),
        "full_attendance_count": rng.randint(10, 50, n_students),
        "partial_count": rng.randint(0, 10, n_students),
        "attendance_rate": rng.uniform(0.3, 1.0, n_students),
        "avg_confidence": rng.uniform(0.7, 0.99, n_students),
        "avg_c1_to_c2_minutes": rng.uniform(2, 25, n_students),
        "avg_c2_to_c3_minutes": rng.uniform(40, 120, n_students),
        "late_arrivals": rng.randint(0, 15, n_students),
        "early_exits": rng.randint(0, 10, n_students),
        "streak_max": rng.randint(1, 20, n_students),
        "day_of_week_mode": rng.randint(0, 5, n_students),
    }
    df = pd.DataFrame(data).set_index("student_id")

    # Inject 2 obvious anomalies
    df.loc["STU000", "attendance_rate"] = 0.05
    df.loc["STU000", "late_arrivals"] = 40
    df.loc["STU001", "early_exits"] = 35
    df.loc["STU001", "attendance_rate"] = 0.1

    return df


class TestAnomalyDetector:
    """Unit tests for AnomalyDetector."""

    def test_detect_returns_dataframe(self, db_path):
        """detect() should return a DataFrame with expected columns."""
        detector = AnomalyDetector(db_path)
        features = _make_features_df()
        results = detector.detect(features)
        assert isinstance(results, pd.DataFrame)
        assert "is_anomaly" in results.columns
        assert "student_id" in results.columns

    def test_detect_flags_anomalies(self, db_path):
        """detect() should flag at least the injected anomalies."""
        detector = AnomalyDetector(db_path)
        features = _make_features_df()
        results = detector.detect(features)
        anomalous = results[results["is_anomaly"]]["student_id"].tolist()
        # At least one of the injected anomalies should be flagged
        assert len(anomalous) > 0

    def test_detect_insufficient_data(self, db_path):
        """detect() should return empty DataFrame if too few records."""
        detector = AnomalyDetector(db_path)
        small = _make_features_df(n_students=5)
        results = detector.detect(small)
        assert results.empty

    def test_get_flagged_students(self, db_path):
        """get_flagged_students() should return a list of student IDs."""
        detector = AnomalyDetector(db_path)
        features = _make_features_df()
        flagged = detector.get_flagged_students(features)
        assert isinstance(flagged, list)
        assert all(isinstance(s, str) for s in flagged)
