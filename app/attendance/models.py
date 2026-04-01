"""Data models for attendance records and checkpoints."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class Checkpoint(str, Enum):
    """The three sequential verification checkpoints."""
    CAMPUS_ENTRY = "C1"
    CLASS_START = "C2"
    CLASS_END = "C3"


class AttendanceStatus(str, Enum):
    """Overall attendance status for a session."""
    PRESENT = "present"         # All 3 checkpoints verified
    PARTIAL = "partial"         # Some checkpoints missing
    ABSENT = "absent"           # No checkpoints recorded
    PROXY_SUSPECT = "proxy"     # Anomaly flagged


@dataclass
class CheckpointEvent:
    """A single checkpoint verification event."""
    student_id: str
    checkpoint: Checkpoint
    timestamp: datetime
    confidence_score: float
    status: str = "verified"

    def to_dict(self) -> dict:
        return {
            "student_id": self.student_id,
            "checkpoint": self.checkpoint.value,
            "timestamp": self.timestamp.isoformat(),
            "confidence_score": self.confidence_score,
            "status": self.status,
        }


@dataclass
class AttendanceRecord:
    """Aggregated attendance for one student in one session.

    Attendance is granted only when C1 ∧ C2 ∧ C3 = True.
    """
    student_id: str
    date: str                     # ISO date string YYYY-MM-DD
    session_id: str               # Unique class session identifier
    c1: Optional[CheckpointEvent] = None
    c2: Optional[CheckpointEvent] = None
    c3: Optional[CheckpointEvent] = None
    status: AttendanceStatus = AttendanceStatus.ABSENT

    @property
    def is_present(self) -> bool:
        """True only if all three checkpoints are verified."""
        return (
            self.c1 is not None
            and self.c2 is not None
            and self.c3 is not None
        )

    def evaluate(self) -> AttendanceStatus:
        """Compute the attendance status from checkpoint data."""
        checkpoints = [self.c1, self.c2, self.c3]
        verified = sum(1 for c in checkpoints if c is not None)
        if verified == 3:
            self.status = AttendanceStatus.PRESENT
        elif verified > 0:
            self.status = AttendanceStatus.PARTIAL
        else:
            self.status = AttendanceStatus.ABSENT
        return self.status


@dataclass
class Student:
    """Enrolled student record."""
    student_id: str
    name: str
    department: str
    enrolled_date: str            # ISO date string
    face_encoding: Optional[list] = field(default=None, repr=False)
