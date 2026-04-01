"""Feature engineering from historical attendance logs."""

import logging
from typing import Optional

import pandas as pd

from app.utils.db import get_connection

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Derives ML-ready features from raw checkpoint event data."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path

    def load_raw_events(self, since_date: Optional[str] = None) -> pd.DataFrame:
        """Load checkpoint events from the database into a DataFrame.

        Args:
            since_date: Optional ISO date to filter events from (inclusive).

        Returns:
            DataFrame with columns: student_id, checkpoint, timestamp,
            confidence_score, status.
        """
        query = "SELECT * FROM checkpoint_events"
        params: list = []
        if since_date:
            query += " WHERE DATE(timestamp) >= ?"
            params.append(since_date)

        with get_connection(self._db_path) as conn:
            df = pd.read_sql_query(query, conn, params=params)

        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def build_features(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Compute per-student behavioral features.

        Generated features:
          - total_sessions: Number of unique dates with any checkpoint
          - full_attendance_count: Sessions with all 3 checkpoints
          - partial_count: Sessions with 1–2 checkpoints
          - attendance_rate: full / total
          - avg_confidence: Mean confidence across all events
          - avg_c1_to_c2_minutes: Average gap between campus entry and class start
          - avg_c2_to_c3_minutes: Average class duration
          - late_arrivals: Sessions where C2 - C1 > 20 min
          - early_exits: Sessions where C3 is missing but C1 and C2 exist
          - streak_max: Longest consecutive full-attendance streak
          - day_of_week_mode: Most common day-of-week for attendance

        Args:
            df: Raw events DataFrame. If None, loads from DB.

        Returns:
            DataFrame indexed by student_id with computed features.
        """
        if df is None:
            df = self.load_raw_events()

        if df.empty:
            return pd.DataFrame()

        df["date"] = df["timestamp"].dt.date

        features = []
        for student_id, group in df.groupby("student_id"):
            daily = group.groupby("date")
            student_features = self._compute_student_features(
                student_id, daily
            )
            features.append(student_features)

        result = pd.DataFrame(features).set_index("student_id")
        logger.info("Built features for %d students", len(result))
        return result

    @staticmethod
    def _compute_student_features(student_id: str, daily) -> dict:
        """Compute features for a single student."""
        total_sessions = 0
        full_count = 0
        partial_count = 0
        confidences = []
        c1_to_c2_gaps = []
        c2_to_c3_gaps = []
        late_arrivals = 0
        early_exits = 0
        presence_streak = 0
        max_streak = 0
        weekdays = []

        for date, day_events in daily:
            total_sessions += 1
            checkpoints = set(day_events["checkpoint"].values)
            confidences.extend(day_events["confidence_score"].tolist())
            weekdays.append(date.weekday() if hasattr(date, "weekday") else 0)

            has_c1 = "C1" in checkpoints
            has_c2 = "C2" in checkpoints
            has_c3 = "C3" in checkpoints

            if has_c1 and has_c2 and has_c3:
                full_count += 1
                presence_streak += 1
                max_streak = max(max_streak, presence_streak)
            else:
                presence_streak = 0
                if has_c1 or has_c2 or has_c3:
                    partial_count += 1

            # Temporal gaps
            if has_c1 and has_c2:
                c1_time = day_events[day_events["checkpoint"] == "C1"]["timestamp"].min()
                c2_time = day_events[day_events["checkpoint"] == "C2"]["timestamp"].min()
                gap = (c2_time - c1_time).total_seconds() / 60.0
                c1_to_c2_gaps.append(gap)
                if gap > 20:
                    late_arrivals += 1

            if has_c2 and has_c3:
                c2_time = day_events[day_events["checkpoint"] == "C2"]["timestamp"].min()
                c3_time = day_events[day_events["checkpoint"] == "C3"]["timestamp"].min()
                gap = (c3_time - c2_time).total_seconds() / 60.0
                c2_to_c3_gaps.append(gap)

            if has_c1 and has_c2 and not has_c3:
                early_exits += 1

        import statistics

        return {
            "student_id": student_id,
            "total_sessions": total_sessions,
            "full_attendance_count": full_count,
            "partial_count": partial_count,
            "attendance_rate": full_count / total_sessions if total_sessions else 0.0,
            "avg_confidence": (
                sum(confidences) / len(confidences) if confidences else 0.0
            ),
            "avg_c1_to_c2_minutes": (
                sum(c1_to_c2_gaps) / len(c1_to_c2_gaps) if c1_to_c2_gaps else 0.0
            ),
            "avg_c2_to_c3_minutes": (
                sum(c2_to_c3_gaps) / len(c2_to_c3_gaps) if c2_to_c3_gaps else 0.0
            ),
            "late_arrivals": late_arrivals,
            "early_exits": early_exits,
            "streak_max": max_streak,
            "day_of_week_mode": (
                statistics.mode(weekdays) if weekdays else -1
            ),
        }
