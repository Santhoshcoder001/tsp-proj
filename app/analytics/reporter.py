"""Attendance reporting and alert generation."""

import logging
from datetime import datetime
from typing import Optional

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from app.analytics.feature_engineering import FeatureEngineer
from app.analytics.anomaly_detector import AnomalyDetector
from app.attendance.validator import AttendanceValidator
from app.utils.db import get_connection

logger = logging.getLogger(__name__)


class Reporter:
    """Generates attendance summaries and behavioral reports."""

    _STATUS_LABELS: tuple[str, ...] = ("present", "partial", "absent")

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._fe = FeatureEngineer(db_path)
        self._ad = AnomalyDetector(db_path)
        self._validator = AttendanceValidator(db_path)

    def daily_summary(self, date: str) -> pd.DataFrame:
        """Generate a daily attendance summary.

        Args:
            date: ISO date string (YYYY-MM-DD).

        Returns:
            DataFrame with student_id, checkpoints present, and status.
        """
        with get_connection(self._db_path) as conn:
            df = pd.read_sql_query(
                """
                SELECT student_id, checkpoint, confidence_score
                FROM checkpoint_events
                WHERE DATE(timestamp) = ?
                """,
                conn,
                params=[date],
            )

        if df.empty:
            return pd.DataFrame(
                columns=["student_id", "C1", "C2", "C3", "status"]
            )

        pivot = df.pivot_table(
            index="student_id",
            columns="checkpoint",
            values="confidence_score",
            aggfunc="first",
        ).reset_index()

        for col in ["C1", "C2", "C3"]:
            if col not in pivot.columns:
                pivot[col] = None

        pivot["status"] = pivot.apply(
            lambda row: "present"
            if pd.notna(row.get("C1")) and pd.notna(row.get("C2")) and pd.notna(row.get("C3"))
            else "partial"
            if any(pd.notna(row.get(c)) for c in ["C1", "C2", "C3"])
            else "absent",
            axis=1,
        )

        return pivot[["student_id", "C1", "C2", "C3", "status"]]

    def behavioral_report(self) -> dict:
        """Generate a full behavioral analytics report.

        Returns:
            Dict with keys: features, anomalies, summary_stats.
        """
        features = self._fe.build_features()

        if features.empty:
            return {"features": features, "anomalies": pd.DataFrame(), "summary_stats": {}}

        anomalies = self._ad.detect(features)

        summary = {
            "total_students": len(features),
            "avg_attendance_rate": features["attendance_rate"].mean(),
            "students_below_75pct": int(
                (features["attendance_rate"] < 0.75).sum()
            ),
            "total_anomalies": int(anomalies["is_anomaly"].sum()) if not anomalies.empty else 0,
            "avg_late_arrivals": features["late_arrivals"].mean(),
            "avg_early_exits": features["early_exits"].mean(),
            "report_generated_at": datetime.utcnow().isoformat(),
        }

        logger.info("Behavioral report generated: %s", summary)

        return {
            "features": features,
            "anomalies": anomalies,
            "summary_stats": summary,
        }

    def export_csv(self, date: str, output_path: str) -> str:
        """Export daily attendance summary to CSV.

        Args:
            date: ISO date string.
            output_path: File path for the CSV output.

        Returns:
            The output path written to.
        """
        summary = self.daily_summary(date)
        summary.to_csv(output_path, index=False)
        logger.info("Exported daily summary to %s", output_path)
        return output_path

    def confusion_matrix_report(
        self,
        date: str,
        ground_truth_df: pd.DataFrame,
        *,
        actual_col: str = "actual_status",
    ) -> dict:
        """Evaluate daily attendance predictions against ground-truth labels.

        Args:
            date: ISO date string (YYYY-MM-DD) to evaluate.
            ground_truth_df: DataFrame containing at least `student_id`
                and a label column (default `actual_status`).
            actual_col: Column name in `ground_truth_df` holding
                ground-truth attendance labels.

        Returns:
            Dict with keys:
              - `overall_metrics`: accuracy/precision/recall/F1 scores
              - `confusion_matrix`: DataFrame (actual x predicted)
              - `per_class_metrics`: DataFrame with precision/recall/F1/support
              - `comparison`: merged labels by student
              - `evaluated_samples`: number of rows evaluated

        Raises:
            ValueError: If required columns are missing or label values are invalid.
        """
        if ground_truth_df.empty:
            raise ValueError("ground_truth_df must not be empty")

        required_cols = {"student_id", actual_col}
        missing = required_cols - set(ground_truth_df.columns)
        if missing:
            raise ValueError(
                f"ground_truth_df missing required columns: {sorted(missing)}"
            )

        labels = list(self._STATUS_LABELS)

        truth = ground_truth_df[["student_id", actual_col]].copy()
        truth = truth.rename(columns={actual_col: "actual_status"})
        truth["actual_status"] = (
            truth["actual_status"].astype(str).str.strip().str.lower()
        )

        predicted = self.daily_summary(date)[["student_id", "status"]].copy()
        predicted = predicted.rename(columns={"status": "predicted_status"})
        predicted["predicted_status"] = (
            predicted["predicted_status"].astype(str).str.strip().str.lower()
        )

        comparison = truth.merge(predicted, on="student_id", how="left")
        # Students absent from predictions are treated as absent for evaluation.
        comparison["predicted_status"] = comparison["predicted_status"].fillna("absent")

        invalid_actual = sorted(set(comparison["actual_status"]) - set(labels))
        if invalid_actual:
            raise ValueError(
                "Invalid values in ground-truth labels: "
                f"{invalid_actual}. Allowed: {labels}"
            )

        invalid_pred = sorted(set(comparison["predicted_status"]) - set(labels))
        if invalid_pred:
            raise ValueError(
                "Invalid values in predicted labels: "
                f"{invalid_pred}. Allowed: {labels}"
            )

        y_true = comparison["actual_status"]
        y_pred = comparison["predicted_status"]

        cm = confusion_matrix(y_true, y_pred, labels=labels)
        cm_df = pd.DataFrame(
            cm,
            index=[f"actual_{label}" for label in labels],
            columns=[f"predicted_{label}" for label in labels],
        )

        overall_metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(
                precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
            ),
            "recall_macro": float(
                recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
            ),
            "f1_macro": float(
                f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
            ),
            "precision_weighted": float(
                precision_score(
                    y_true, y_pred, labels=labels, average="weighted", zero_division=0
                )
            ),
            "recall_weighted": float(
                recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
            ),
            "f1_weighted": float(
                f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
            ),
        }

        report = classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=labels,
            output_dict=True,
            zero_division=0,
        )
        per_class_metrics = pd.DataFrame(report).T.loc[
            labels, ["precision", "recall", "f1-score", "support"]
        ]
        per_class_metrics.index.name = "label"

        return {
            "overall_metrics": overall_metrics,
            "confusion_matrix": cm_df,
            "per_class_metrics": per_class_metrics,
            "comparison": comparison,
            "evaluated_samples": int(len(comparison)),
        }

    def confusion_matrix_report_from_csv(
        self,
        date: str,
        ground_truth_csv_path: str,
        *,
        actual_col: str = "actual_status",
    ) -> dict:
        """Evaluate attendance predictions using a ground-truth CSV file.

        The CSV must include `student_id` and `actual_col` columns.
        """
        truth_df = pd.read_csv(ground_truth_csv_path)
        return self.confusion_matrix_report(date, truth_df, actual_col=actual_col)
