"""Attendance checkpoint logger — writes events to the database."""

import logging
from datetime import datetime

from app.attendance.models import Checkpoint, CheckpointEvent
from app.utils.db import get_connection

logger = logging.getLogger(__name__)


class AttendanceLogger:
    """Persists checkpoint events to the SQLite database."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path

    def log_checkpoint(
        self,
        student_id: str,
        checkpoint: Checkpoint,
        timestamp: datetime,
        confidence_score: float,
    ) -> CheckpointEvent:
        """Record a checkpoint event.

        Args:
            student_id: Unique student identifier.
            checkpoint: Which checkpoint (C1, C2, C3).
            timestamp: UTC timestamp of the event.
            confidence_score: Match confidence (0.0–1.0).

        Returns:
            The persisted CheckpointEvent.
        """
        event = CheckpointEvent(
            student_id=student_id,
            checkpoint=checkpoint,
            timestamp=timestamp,
            confidence_score=confidence_score,
        )

        with get_connection(self._db_path) as conn:
            conn.execute(
                """
                INSERT INTO checkpoint_events
                    (student_id, checkpoint, timestamp, confidence_score, status)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    event.student_id,
                    event.checkpoint.value,
                    event.timestamp.isoformat(),
                    event.confidence_score,
                    event.status,
                ),
            )

        logger.debug("Logged %s for student %s", checkpoint.value, student_id)
        return event

    def get_events_for_student(
        self, student_id: str, date: str
    ) -> list[CheckpointEvent]:
        """Retrieve all checkpoint events for a student on a given date.

        Args:
            student_id: Student identifier.
            date: ISO date string (YYYY-MM-DD).

        Returns:
            List of CheckpointEvent objects.
        """
        with get_connection(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT student_id, checkpoint, timestamp, confidence_score, status
                FROM checkpoint_events
                WHERE student_id = ? AND DATE(timestamp) = ?
                ORDER BY timestamp
                """,
                (student_id, date),
            ).fetchall()

        events = []
        for row in rows:
            events.append(
                CheckpointEvent(
                    student_id=row[0],
                    checkpoint=Checkpoint(row[1]),
                    timestamp=datetime.fromisoformat(row[2]),
                    confidence_score=row[3],
                    status=row[4],
                )
            )
        return events
