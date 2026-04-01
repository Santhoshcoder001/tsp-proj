"""Tests for attendance reporting metrics and confusion matrix evaluation."""

from datetime import datetime, timezone

import pandas as pd
import pytest

from app.analytics.reporter import Reporter
from app.attendance.logger import AttendanceLogger
from app.attendance.models import Checkpoint
from app.utils.db import get_connection, init_db


@pytest.fixture
def db_path(tmp_path):
    """Create a temporary database for reporting tests."""
    path = str(tmp_path / "test_reporter.db")
    init_db(path)
    return path


def _add_student(db_path: str, student_id: str, name: str) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO students (student_id, name, department, enrolled_date, face_encoding)
            VALUES (?, ?, ?, ?, ?)
            """,
            (student_id, name, "CS", "2026-03-01", None),
        )


class TestReporterMetrics:
    """Unit tests for confusion matrix + classification metrics reporting."""

    def test_confusion_matrix_report_perfect_scores(self, db_path):
        """Perfectly matching labels should yield perfect metrics."""
        _add_student(db_path, "STU001", "Alice")
        _add_student(db_path, "STU002", "Bob")
        _add_student(db_path, "STU003", "Cara")

        logger = AttendanceLogger(db_path)
        base = datetime(2026, 3, 2, 8, 0, tzinfo=timezone.utc)

        # STU001 -> present
        logger.log_checkpoint("STU001", Checkpoint.CAMPUS_ENTRY, base, 0.95)
        logger.log_checkpoint("STU001", Checkpoint.CLASS_START, base, 0.96)
        logger.log_checkpoint("STU001", Checkpoint.CLASS_END, base, 0.94)

        # STU002 -> partial
        logger.log_checkpoint("STU002", Checkpoint.CAMPUS_ENTRY, base, 0.91)

        # STU003 -> absent (no events)

        truth = pd.DataFrame(
            {
                "student_id": ["STU001", "STU002", "STU003"],
                "actual_status": ["present", "partial", "absent"],
            }
        )

        reporter = Reporter(db_path)
        result = reporter.confusion_matrix_report("2026-03-02", truth)

        metrics = result["overall_metrics"]
        assert metrics["accuracy"] == pytest.approx(1.0)
        assert metrics["precision_macro"] == pytest.approx(1.0)
        assert metrics["recall_macro"] == pytest.approx(1.0)
        assert metrics["f1_macro"] == pytest.approx(1.0)

        cm = result["confusion_matrix"]
        assert int(cm.loc["actual_present", "predicted_present"]) == 1
        assert int(cm.loc["actual_partial", "predicted_partial"]) == 1
        assert int(cm.loc["actual_absent", "predicted_absent"]) == 1

    def test_confusion_matrix_missing_prediction_defaults_absent(self, db_path):
        """Missing predictions should be evaluated as predicted `absent`."""
        _add_student(db_path, "STU004", "Dana")

        truth = pd.DataFrame(
            {
                "student_id": ["STU004"],
                "actual_status": ["present"],
            }
        )

        reporter = Reporter(db_path)
        result = reporter.confusion_matrix_report("2026-03-02", truth)

        cm = result["confusion_matrix"]
        assert int(cm.loc["actual_present", "predicted_absent"]) == 1
        assert result["overall_metrics"]["accuracy"] == pytest.approx(0.0)

    def test_confusion_matrix_report_from_csv(self, db_path, tmp_path):
        """CSV-based evaluator should produce equivalent metrics."""
        _add_student(db_path, "STU005", "Evan")

        logger = AttendanceLogger(db_path)
        ts = datetime(2026, 3, 2, 8, 0, tzinfo=timezone.utc)
        logger.log_checkpoint("STU005", Checkpoint.CAMPUS_ENTRY, ts, 0.93)
        logger.log_checkpoint("STU005", Checkpoint.CLASS_START, ts, 0.93)
        logger.log_checkpoint("STU005", Checkpoint.CLASS_END, ts, 0.93)

        csv_path = tmp_path / "ground_truth.csv"
        pd.DataFrame(
            {
                "student_id": ["STU005"],
                "actual_status": ["present"],
            }
        ).to_csv(csv_path, index=False)

        reporter = Reporter(db_path)
        result = reporter.confusion_matrix_report_from_csv("2026-03-02", str(csv_path))
        assert result["overall_metrics"]["accuracy"] == pytest.approx(1.0)

    def test_confusion_matrix_report_invalid_label(self, db_path):
        """Unknown ground-truth labels should raise ValueError."""
        truth = pd.DataFrame(
            {
                "student_id": ["STU999"],
                "actual_status": ["late"],
            }
        )

        reporter = Reporter(db_path)
        with pytest.raises(ValueError):
            reporter.confusion_matrix_report("2026-03-02", truth)
