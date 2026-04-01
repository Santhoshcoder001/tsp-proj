"""Screen 1 — Campus Entry Gate checkpoint.

Captures a face at the campus entrance and logs checkpoint C1.
"""

import logging
import time
from datetime import datetime, timezone

import cv2

from app.core.camera import open_camera
from app.core.face_detector import FaceDetector
from app.core.face_encoder import FaceEncoder
from app.core.face_matcher import FaceMatcher
from app.attendance.logger import AttendanceLogger
from app.attendance.models import Checkpoint
from app.utils.db import get_connection, load_known_encodings

logger = logging.getLogger(__name__)

WINDOW_NAME = "Campus Entry — Checkpoint C1"


def run(camera_id: int, db_path: str) -> None:
    """Launch the campus entry checkpoint screen.

    Continuously reads frames from the camera, detects and identifies
    faces, and logs C1 checkpoint events to the database.

    Args:
        camera_id: OpenCV camera index.
        db_path: Path to the SQLite attendance database.
    """
    detector = FaceDetector()
    encoder = FaceEncoder()

    with get_connection(db_path) as conn:
        known_encodings = load_known_encodings(conn)

    matcher = FaceMatcher(known_encodings=known_encodings)
    att_logger = AttendanceLogger(db_path)

    logger.info("Campus Entry screen started (camera %d)", camera_id)
    min_duration = 60  # seconds

    with open_camera(camera_id) as cam:
        start_time = time.monotonic()
        while True:
            elapsed = time.monotonic() - start_time
            frame = cam.read()
            display = frame.copy()

            face_rect = detector.detect_largest(frame)

            if face_rect is not None:
                # Draw bounding box
                x, y, w, h = detector.to_bbox(face_rect)
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Encode and match
                encoding = encoder.encode(frame, face_rect)
                student_id, distance = matcher.match(encoding)

                if student_id is not None:
                    confidence = max(0.0, 1.0 - distance)
                    label = f"{student_id} ({confidence:.2f})"
                    cv2.putText(
                        display, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                    )

                    att_logger.log_checkpoint(
                        student_id=student_id,
                        checkpoint=Checkpoint.CAMPUS_ENTRY,
                        timestamp=datetime.now(timezone.utc),
                        confidence_score=confidence,
                    )
                    logger.info(
                        "C1 logged: student=%s confidence=%.3f",
                        student_id, confidence,
                    )
                else:
                    cv2.putText(
                        display, "Unknown", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                    )

            # Show remaining lock time
            remaining = max(0, min_duration - elapsed)
            if remaining > 0:
                cv2.putText(
                    display, f"Locked: {int(remaining)}s remaining", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
                )

            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") and elapsed >= min_duration:
                break

    cv2.destroyWindow(WINDOW_NAME)
    logger.info("Campus Entry screen stopped")
