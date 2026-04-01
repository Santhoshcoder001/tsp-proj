"""Check attendance status for students.

Usage:
    python -m app.check_attendance --date 2026-03-02
    python -m app.check_attendance --date 2026-03-02 --student STU001
"""

import argparse
import logging
from datetime import date

from app import config
from app.attendance.validator import AttendanceValidator
from app.utils.db import get_connection, init_db

logging.basicConfig(level=logging.INFO, format=config.LOG_FORMAT)
logger = logging.getLogger(__name__)


def check(target_date: str, student_id: str | None = None) -> None:
    """Display attendance status."""
    db_path = str(config.DB_PATH)
    init_db(db_path)
    validator = AttendanceValidator(db_path)

    # Get all students or a specific one
    with get_connection(db_path) as conn:
        if student_id:
            rows = conn.execute(
                "SELECT student_id, name FROM students WHERE student_id = ?",
                (student_id,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT student_id, name FROM students").fetchall()

    if not rows:
        print("No enrolled students found." if not student_id else f"Student {student_id} not found.")
        return

    # Get raw checkpoint events for the date
    with get_connection(db_path) as conn:
        events = conn.execute(
            """
            SELECT student_id, checkpoint, timestamp, confidence_score
            FROM checkpoint_events
            WHERE DATE(timestamp) = ?
            ORDER BY student_id, timestamp
            """,
            (target_date,),
        ).fetchall()

    # Header
    print(f"\n{'='*70}")
    print(f"  ATTENDANCE REPORT — {target_date}")
    print(f"{'='*70}")
    print(f"  {'Student ID':<12} {'Name':<20} {'C1':^6} {'C2':^6} {'C3':^6} {'Status':<10}")
    print(f"  {'-'*12} {'-'*20} {'-'*6} {'-'*6} {'-'*6} {'-'*10}")

    for sid, name in rows:
        record = validator.validate(sid, target_date, "SESSION01")
        c1 = "YES" if record.c1 else " - "
        c2 = "YES" if record.c2 else " - "
        c3 = "YES" if record.c3 else " - "
        status = record.status.value.upper()
        print(f"  {sid:<12} {name:<20} {c1:^6} {c2:^6} {c3:^6} {status:<10}")

    print(f"{'='*70}")

    # Summary
    total = len(rows)
    present_count = sum(
        1 for sid, _ in rows
        if validator.validate(sid, target_date, "SESSION01").status.value == "present"
    )
    print(f"  Total: {total}  |  Present: {present_count}  |  Absent/Partial: {total - present_count}")
    print()

    # Show raw events if --student was specified
    if student_id and events:
        print(f"  Checkpoint Log for {student_id}:")
        print(f"  {'Checkpoint':<12} {'Time':<25} {'Confidence':<12}")
        print(f"  {'-'*12} {'-'*25} {'-'*12}")
        for eid, cp, ts, conf in events:
            if eid == student_id:
                print(f"  {cp:<12} {ts:<25} {conf:<12.3f}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Check attendance status")
    parser.add_argument(
        "--date", default=date.today().isoformat(),
        help="Date to check (YYYY-MM-DD, default: today)",
    )
    parser.add_argument(
        "--student", default=None,
        help="Check a specific student ID",
    )
    args = parser.parse_args()

    check(args.date, args.student)


if __name__ == "__main__":
    main()
