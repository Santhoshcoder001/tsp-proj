"""Attendance validator — enforces the C1 ∧ C2 ∧ C3 rule."""

import logging
from datetime import datetime

from app import config
from app.attendance.logger import AttendanceLogger
from app.attendance.models import (
    AttendanceRecord,
    AttendanceStatus,
    Checkpoint,
)

logger = logging.getLogger(__name__)


class AttendanceValidator:
    """Validates full-session attendance using three-checkpoint logic."""

    def __init__(self, db_path: str) -> None:
        self._logger = AttendanceLogger(db_path)

    def validate(self, student_id: str, date: str, session_id: str) -> AttendanceRecord:
        """Evaluate whether a student has validated attendance for a session.

        Attendance = C1 ∧ C2 ∧ C3, with temporal constraints:
          - C2.timestamp - C1.timestamp <= CAMPUS_TO_CLASS_TIMEOUT
          - C3.timestamp - C2.timestamp <= CLASS_SESSION_MAX_DURATION

        Args:
            student_id: The student to validate.
            date: ISO date (YYYY-MM-DD) of the session.
            session_id: Unique identifier for the class session.

        Returns:
            AttendanceRecord with computed status.
        """
        events = self._logger.get_events_for_student(student_id, date)

        record = AttendanceRecord(
            student_id=student_id,
            date=date,
            session_id=session_id,
        )

        # Map events to checkpoints (take the first occurrence of each)
        for event in events:
            if event.checkpoint == Checkpoint.CAMPUS_ENTRY and record.c1 is None:
                record.c1 = event
            elif event.checkpoint == Checkpoint.CLASS_START and record.c2 is None:
                record.c2 = event
            elif event.checkpoint == Checkpoint.CLASS_END and record.c3 is None:
                record.c3 = event

        # Basic presence check
        record.evaluate()

        # Temporal constraint validation
        if record.is_present:
            if not self._check_temporal_constraints(record):
                record.status = AttendanceStatus.PARTIAL
                logger.warning(
                    "Temporal constraint violated for student %s on %s",
                    student_id, date,
                )

        logger.info(
            "Validation result: student=%s date=%s status=%s",
            student_id, date, record.status.value,
        )
        return record

    @staticmethod
    def _check_temporal_constraints(record: AttendanceRecord) -> bool:
        """Verify timestamps are within allowed windows."""
        assert record.c1 and record.c2 and record.c3

        c1_to_c2 = (record.c2.timestamp - record.c1.timestamp).total_seconds()
        c2_to_c3 = (record.c3.timestamp - record.c2.timestamp).total_seconds()

        if c1_to_c2 < 0 or c1_to_c2 > config.CAMPUS_TO_CLASS_TIMEOUT:
            return False
        if c2_to_c3 < 0 or c2_to_c3 > config.CLASS_SESSION_MAX_DURATION:
            return False
        return True

    def validate_batch(
        self, student_ids: list[str], date: str, session_id: str
    ) -> list[AttendanceRecord]:
        """Validate attendance for multiple students."""
        return [
            self.validate(sid, date, session_id) for sid in student_ids
        ]
