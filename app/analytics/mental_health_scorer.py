"""Mental health scoring module — weekly behavioral risk assessment."""

import logging
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

from app import config
from app.utils.db import get_connection

logger = logging.getLogger(__name__)


class RiskCategory(str, Enum):
    """Mental health risk classification tiers."""
    STABLE = "Stable"
    MILD = "Mild"
    MODERATE = "Moderate"
    HIGH = "High"


# Weights for each behavioral metric (must sum to 1.0)
METRIC_WEIGHTS = {
    "attendance_ratio": 0.30,
    "absence_streak": 0.20,
    "early_exit_freq": 0.15,
    "campus_only_ratio": 0.15,
    "variance": 0.10,
    "trend_slope": 0.10,
}

# Anomaly penalty subtracted from the final score when anomaly is detected
ANOMALY_PENALTY = 10

# Risk category thresholds (score out of 100)
RISK_THRESHOLDS = {
    RiskCategory.STABLE: 75,    # score >= 75
    RiskCategory.MILD: 50,      # 50 <= score < 75
    RiskCategory.MODERATE: 25,  # 25 <= score < 50
    # HIGH: score < 25
}


class MentalHealthScorer:
    """Calculates a weekly behavioral score (0–100) per student and classifies
    risk as Stable, Mild, Moderate, or High.

    Metrics used:
        - attendance_ratio:  fraction of days with full attendance (C1∧C2∧C3)
        - absence_streak:    longest consecutive days absent in the week
        - early_exit_freq:   fraction of attended days with C1+C2 but no C3
        - campus_only_ratio: fraction of attended days with only C1 (no C2/C3)
        - variance:          day-to-day variance of a presence indicator
        - trend_slope:       linear trend slope across the 7 days
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path

    # ── Public API ────────────────────────────────────────────────────────

    def score_week(
        self,
        week_start: str,
        anomaly_flags: Optional[set[str]] = None,
    ) -> pd.DataFrame:
        """Compute mental health scores for all students for a given week.

        Args:
            week_start: ISO date string (YYYY-MM-DD) for the Monday of the week.
            anomaly_flags: Optional set of student IDs flagged as anomalous.

        Returns:
            DataFrame with columns: student_id, attendance_ratio,
            absence_streak, early_exit_freq, campus_only_ratio, variance,
            trend_slope, raw_score, adjusted_score, risk_category.
        """
        week_end = (
            pd.Timestamp(week_start) + pd.Timedelta(days=6)
        ).strftime("%Y-%m-%d")

        events = self._load_week_events(week_start, week_end)
        if events.empty:
            logger.warning("No events found for week starting %s", week_start)
            return pd.DataFrame()

        student_ids = events["student_id"].unique()
        results = []

        for sid in student_ids:
            student_events = events[events["student_id"] == sid]
            metrics = self._compute_metrics(student_events, week_start, week_end)
            normalized = self._normalize(metrics)
            raw_score = self._weighted_score(normalized)

            is_anomaly = anomaly_flags and sid in anomaly_flags
            adjusted_score = max(0.0, raw_score - ANOMALY_PENALTY) if is_anomaly else raw_score
            risk = self._classify(adjusted_score)

            results.append({
                "student_id": sid,
                **metrics,
                "raw_score": round(raw_score, 2),
                "adjusted_score": round(adjusted_score, 2),
                "is_anomaly": bool(is_anomaly),
                "risk_category": risk.value,
            })

        df = pd.DataFrame(results)
        logger.info(
            "Scored %d students for week %s: %s",
            len(df),
            week_start,
            df["risk_category"].value_counts().to_dict(),
        )
        return df

    # ── Data Loading ──────────────────────────────────────────────────────

    def _load_week_events(self, week_start: str, week_end: str) -> pd.DataFrame:
        query = (
            "SELECT student_id, checkpoint, timestamp, confidence_score "
            "FROM checkpoint_events "
            "WHERE DATE(timestamp) BETWEEN ? AND ?"
        )
        with get_connection(self._db_path) as conn:
            df = pd.read_sql_query(query, conn, params=[week_start, week_end])
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df["date"] = df["timestamp"].dt.date
        return df

    # ── Metric Computation ────────────────────────────────────────────────

    def _compute_metrics(
        self, student_events: pd.DataFrame, week_start: str, week_end: str
    ) -> dict:
        """Compute the six raw behavioral metrics for one student in one week."""
        week_dates = pd.date_range(week_start, week_end).date
        total_days = len(week_dates)

        daily = student_events.groupby("date")
        daily_checkpoints: dict[object, set[str]] = {}
        for date, grp in daily:
            daily_checkpoints[date] = set(grp["checkpoint"].values)

        # Binary presence per day (1 = full attendance, 0 = not)
        presence = []
        for d in week_dates:
            cps = daily_checkpoints.get(d, set())
            presence.append(1 if {"C1", "C2", "C3"} <= cps else 0)

        full_days = sum(presence)
        attended_days = sum(
            1 for d in week_dates if daily_checkpoints.get(d, set())
        )

        # 1. Attendance ratio
        attendance_ratio = full_days / total_days if total_days else 0.0

        # 2. Longest absence streak
        absence_streak = self._longest_streak(presence, target=0)

        # 3. Early exit frequency: days with C1+C2 but no C3
        early_exits = sum(
            1
            for d in week_dates
            if "C1" in daily_checkpoints.get(d, set())
            and "C2" in daily_checkpoints.get(d, set())
            and "C3" not in daily_checkpoints.get(d, set())
        )
        early_exit_freq = early_exits / attended_days if attended_days else 0.0

        # 4. Campus-only ratio: days with only C1 (no C2, no C3)
        campus_only = sum(
            1
            for d in week_dates
            if "C1" in daily_checkpoints.get(d, set())
            and "C2" not in daily_checkpoints.get(d, set())
            and "C3" not in daily_checkpoints.get(d, set())
        )
        campus_only_ratio = campus_only / attended_days if attended_days else 0.0

        # 5. Variance of daily presence indicator
        variance = float(np.var(presence)) if len(presence) > 1 else 0.0

        # 6. Trend slope (linear regression over day indices)
        trend_slope = self._trend_slope(presence)

        return {
            "attendance_ratio": round(attendance_ratio, 4),
            "absence_streak": absence_streak,
            "early_exit_freq": round(early_exit_freq, 4),
            "campus_only_ratio": round(campus_only_ratio, 4),
            "variance": round(variance, 4),
            "trend_slope": round(trend_slope, 4),
        }

    # ── Normalization & Scoring ───────────────────────────────────────────

    @staticmethod
    def _normalize(metrics: dict) -> dict:
        """Normalize each metric to 0–1 where 1 = best (healthiest).

        - attendance_ratio: already 0–1, higher is better → keep as-is
        - absence_streak: 0–7 days, lower is better → invert
        - early_exit_freq: 0–1, lower is better → invert
        - campus_only_ratio: 0–1, lower is better → invert
        - variance: 0–0.25 (max for binary), lower is better → invert
        - trend_slope: negative is worsening → shift and scale
        """
        return {
            "attendance_ratio": metrics["attendance_ratio"],
            "absence_streak": 1.0 - (metrics["absence_streak"] / 7.0),
            "early_exit_freq": 1.0 - metrics["early_exit_freq"],
            "campus_only_ratio": 1.0 - metrics["campus_only_ratio"],
            "variance": 1.0 - min(metrics["variance"] / 0.25, 1.0),
            "trend_slope": np.clip((metrics["trend_slope"] + 1.0) / 2.0, 0.0, 1.0),
        }

    @staticmethod
    def _weighted_score(normalized: dict) -> float:
        """Compute weighted sum and scale to 0–100."""
        score = sum(
            normalized[metric] * weight
            for metric, weight in METRIC_WEIGHTS.items()
        )
        return round(float(score) * 100.0, 2)

    @staticmethod
    def _classify(score: float) -> RiskCategory:
        """Map a 0–100 score to a risk category."""
        if score >= RISK_THRESHOLDS[RiskCategory.STABLE]:
            return RiskCategory.STABLE
        if score >= RISK_THRESHOLDS[RiskCategory.MILD]:
            return RiskCategory.MILD
        if score >= RISK_THRESHOLDS[RiskCategory.MODERATE]:
            return RiskCategory.MODERATE
        return RiskCategory.HIGH

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _longest_streak(sequence: list[int], target: int = 0) -> int:
        """Return the longest consecutive run of *target* in *sequence*."""
        max_streak = current = 0
        for val in sequence:
            if val == target:
                current += 1
                max_streak = max(max_streak, current)
            else:
                current = 0
        return max_streak

    @staticmethod
    def _trend_slope(presence: list[int]) -> float:
        """Fit a simple linear regression and return the slope.

        Positive slope → improving attendance trend.
        Negative slope → declining attendance trend.
        """
        n = len(presence)
        if n < 2:
            return 0.0
        x = np.arange(n, dtype=float)
        y = np.array(presence, dtype=float)
        slope = float(np.polyfit(x, y, 1)[0])
        return slope
