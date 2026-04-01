"""Database helpers — SQLite connection management and schema init."""

import json
import sqlite3
from contextlib import contextmanager
from typing import Generator

import numpy as np


@contextmanager
def get_connection(db_path: str) -> Generator[sqlite3.Connection, None, None]:
    """Context manager for SQLite connections.

    Args:
        db_path: Path to the SQLite database file.

    Yields:
        sqlite3.Connection with autocommit on exit.
    """
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str) -> None:
    """Create database tables if they don't exist.

    Args:
        db_path: Path to the SQLite database file.
    """
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                student_id   TEXT PRIMARY KEY,
                name         TEXT NOT NULL,
                department   TEXT NOT NULL,
                enrolled_date TEXT NOT NULL,
                face_encoding TEXT  -- JSON-serialized 128-d vector
            );

            CREATE TABLE IF NOT EXISTS checkpoint_events (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id       TEXT NOT NULL,
                checkpoint       TEXT NOT NULL CHECK(checkpoint IN ('C1','C2','C3')),
                timestamp        TEXT NOT NULL,
                confidence_score REAL NOT NULL,
                status           TEXT NOT NULL DEFAULT 'verified',
                FOREIGN KEY (student_id) REFERENCES students(student_id)
            );

            CREATE INDEX IF NOT EXISTS idx_events_student_date
                ON checkpoint_events(student_id, DATE(timestamp));

            CREATE TABLE IF NOT EXISTS attendance_records (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id  TEXT NOT NULL,
                date        TEXT NOT NULL,
                session_id  TEXT NOT NULL,
                status      TEXT NOT NULL DEFAULT 'absent',
                FOREIGN KEY (student_id) REFERENCES students(student_id),
                UNIQUE(student_id, date, session_id)
            );

            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt          TEXT NOT NULL,
                role          TEXT NOT NULL CHECK(role IN ('admin','faculty','student')),
                display_name  TEXT NOT NULL DEFAULT ''
            );
            """
        )


def load_known_encodings(conn: sqlite3.Connection) -> dict[str, np.ndarray]:
    """Load all enrolled student face encodings from the database.

    Args:
        conn: Active SQLite connection.

    Returns:
        Dict mapping student_id -> numpy array (128,).
    """
    rows = conn.execute(
        "SELECT student_id, face_encoding FROM students WHERE face_encoding IS NOT NULL"
    ).fetchall()

    encodings: dict[str, np.ndarray] = {}
    for student_id, enc_json in rows:
        vec = json.loads(enc_json)
        encodings[student_id] = np.array(vec, dtype=np.float64)
    return encodings


def save_encoding(
    conn: sqlite3.Connection, student_id: str, encoding: np.ndarray
) -> None:
    """Save or update a student's face encoding.

    Args:
        conn: Active SQLite connection.
        student_id: Student identifier.
        encoding: 128-d face embedding.
    """
    enc_json = json.dumps(encoding.tolist())
    conn.execute(
        """
        UPDATE students SET face_encoding = ? WHERE student_id = ?
        """,
        (enc_json, student_id),
    )
