"""Enroll a student's face into the attendance system.

Usage:
    python -m app.enroll --id STU001 --name "John Doe" --department "CS"

This will:
  1. Open the camera and show a live preview
  2. Press SPACE to capture the face
  3. Encode the face and save to the database + data/known_faces/
"""

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from app import config
from app.core.camera import open_camera
from app.core.face_detector import FaceDetector
from app.core.face_encoder import FaceEncoder
from app.utils.db import get_connection, init_db, save_encoding

logging.basicConfig(level=logging.INFO, format=config.LOG_FORMAT)
logger = logging.getLogger(__name__)

WINDOW_NAME = "Enroll Face — Press SPACE to capture, Q to quit"


def enroll(student_id: str, name: str, department: str, camera_id: int = 0) -> None:
    """Capture and enroll a student's face."""
    init_db(str(config.DB_PATH))

    detector = FaceDetector()
    encoder = FaceEncoder()

    logger.info("Starting enrollment for %s (%s)", student_id, name)

    with open_camera(camera_id) as cam:
        while True:
            frame = cam.read()
            display = frame.copy()

            face_rect = detector.detect_largest(frame)

            if face_rect is not None:
                x, y, w, h = detector.to_bbox(face_rect)
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    display, "Face detected — press SPACE to capture",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )
            else:
                cv2.putText(
                    display, "No face detected — look at camera",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                )

            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" ") and face_rect is not None:
                # Encode the face
                encoding = encoder.encode(frame, face_rect)

                # Save image to known_faces folder
                face_dir = config.KNOWN_FACES_DIR / student_id
                face_dir.mkdir(parents=True, exist_ok=True)
                img_path = face_dir / "face_001.jpg"
                # Don't overwrite — find next available name
                counter = 1
                while img_path.exists():
                    counter += 1
                    img_path = face_dir / f"face_{counter:03d}.jpg"
                cv2.imwrite(str(img_path), frame)
                logger.info("Saved face image to %s", img_path)

                # Insert/update student in database
                import json
                enc_json = json.dumps(encoding.tolist())

                with get_connection(str(config.DB_PATH)) as conn:
                    conn.execute(
                        """
                        INSERT INTO students (student_id, name, department, enrolled_date, face_encoding)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(student_id) DO UPDATE SET
                            face_encoding = excluded.face_encoding,
                            name = excluded.name
                        """,
                        (student_id, name, department, date.today().isoformat(), enc_json),
                    )

                logger.info(
                    "Enrolled %s (%s) — encoding saved to database", student_id, name
                )
                cv2.destroyWindow(WINDOW_NAME)
                return

            if key == ord("q"):
                logger.info("Enrollment cancelled")
                break

    cv2.destroyWindow(WINDOW_NAME)


def main() -> None:
    parser = argparse.ArgumentParser(description="Enroll a student face")
    parser.add_argument("--id", required=True, help="Student ID (e.g. STU001)")
    parser.add_argument("--name", required=True, help="Student full name")
    parser.add_argument("--department", default="General", help="Department name")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    args = parser.parse_args()

    enroll(args.id, args.name, args.department, args.camera)


if __name__ == "__main__":
    main()
