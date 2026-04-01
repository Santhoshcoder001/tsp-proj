"""Tests for attendance validator — C1 ∧ C2 ∧ C3 rule."""

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from app.attendance.models import AttendanceStatus, Checkpoint
from app.attendance.logger import AttendanceLogger
from app.attendance.validator import AttendanceValidator
from app.utils.db import init_db


@pytest.fixture
def db_path(tmp_path):
    """Create a temporary database for testing."""
    path = str(tmp_path / "test_attendance.db")
    init_db(path)
    return path


class TestAttendanceValidator:
    """Unit tests for the C1 ∧ C2 ∧ C3 attendance rule."""

    def _log_event(self, db_path, student_id, checkpoint, timestamp, confidence=0.95):
        logger = AttendanceLogger(db_path)
        logger.log_checkpoint(student_id, checkpoint, timestamp, confidence)

    def test_all_three_checkpoints_present(self, db_path):
        """Student with C1, C2, C3 should be marked PRESENT."""
        base = datetime(2026, 3, 2, 8, 0, tzinfo=timezone.utc)
        self._log_event(db_path, "STU001", Checkpoint.CAMPUS_ENTRY, base)
        self._log_event(db_path, "STU001", Checkpoint.CLASS_START, base + timedelta(minutes=10))
        self._log_event(db_path, "STU001", Checkpoint.CLASS_END, base + timedelta(hours=1))

        validator = AttendanceValidator(db_path)
        record = validator.validate("STU001", "2026-03-02", "SESSION01")
        assert record.status == AttendanceStatus.PRESENT
        assert record.is_present

    def test_missing_c3_is_partial(self, db_path):
        """Student with C1+C2 but no C3 should be PARTIAL (early exit)."""
        base = datetime(2026, 3, 2, 8, 0, tzinfo=timezone.utc)
        self._log_event(db_path, "STU002", Checkpoint.CAMPUS_ENTRY, base)
        self._log_event(db_path, "STU002", Checkpoint.CLASS_START, base + timedelta(minutes=10))

        validator = AttendanceValidator(db_path)
        record = validator.validate("STU002", "2026-03-02", "SESSION01")
        assert record.status == AttendanceStatus.PARTIAL

    def test_missing_c1_is_partial(self, db_path):
        """Student with C2+C3 but no C1 should be PARTIAL."""
        base = datetime(2026, 3, 2, 9, 0, tzinfo=timezone.utc)
        self._log_event(db_path, "STU003", Checkpoint.CLASS_START, base)
        self._log_event(db_path, "STU003", Checkpoint.CLASS_END, base + timedelta(hours=1))

        validator = AttendanceValidator(db_path)
        record = validator.validate("STU003", "2026-03-02", "SESSION01")
        assert record.status == AttendanceStatus.PARTIAL

    def test_no_events_is_absent(self, db_path):
        """Student with no checkpoint events should be ABSENT."""
        validator = AttendanceValidator(db_path)
        record = validator.validate("STU004", "2026-03-02", "SESSION01")
        assert record.status == AttendanceStatus.ABSENT

    def test_temporal_violation_campus_to_class_too_long(self, db_path):
        """C2 too far after C1 should violate temporal constraint → PARTIAL."""
        base = datetime(2026, 3, 2, 7, 0, tzinfo=timezone.utc)
        self._log_event(db_path, "STU005", Checkpoint.CAMPUS_ENTRY, base)
        # 2 hours later — exceeds 30-min timeout
        self._log_event(db_path, "STU005", Checkpoint.CLASS_START, base + timedelta(hours=2))
        self._log_event(db_path, "STU005", Checkpoint.CLASS_END, base + timedelta(hours=3))

        validator = AttendanceValidator(db_path)
        record = validator.validate("STU005", "2026-03-02", "SESSION01")
        assert record.status == AttendanceStatus.PARTIAL

    def test_validate_batch(self, db_path):
        """validate_batch should return records for all provided students."""
        validator = AttendanceValidator(db_path)
        records = validator.validate_batch(
            ["STU001", "STU002", "STU003"], "2026-03-02", "SESSION01"
        )
        assert len(records) == 3
