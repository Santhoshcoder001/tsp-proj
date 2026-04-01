"""Anomaly detection for irregular attendance patterns."""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from app import config
from app.analytics.feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)

# Features used by the anomaly detection models
FEATURE_COLUMNS = [
    "attendance_rate",
    "avg_confidence",
    "avg_c1_to_c2_minutes",
    "avg_c2_to_c3_minutes",
    "late_arrivals",
    "early_exits",
    "partial_count",
    "streak_max",
]


class AnomalyDetector:
    """Detects students with irregular attendance patterns using ML."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._fe = FeatureEngineer(db_path)
        self._scaler = StandardScaler()
        self._isolation_forest = IsolationForest(
            contamination=config.ANOMALY_CONTAMINATION,
            random_state=42,
            n_estimators=100,
        )
        self._lof = LocalOutlierFactor(
            n_neighbors=20,
            contamination=config.ANOMALY_CONTAMINATION,
            novelty=False,
        )

    def detect(
        self, features_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """Run anomaly detection on student attendance features.

        Args:
            features_df: Pre-computed features DataFrame. If None,
                         builds features from the database.

        Returns:
            DataFrame with columns: student_id, isolation_forest_score,
            lof_score, is_anomaly.
        """
        if features_df is None:
            features_df = self._fe.build_features()

        if len(features_df) < config.MIN_RECORDS_FOR_ANALYSIS:
            logger.warning(
                "Insufficient data for anomaly detection (%d records, need %d)",
                len(features_df),
                config.MIN_RECORDS_FOR_ANALYSIS,
            )
            return pd.DataFrame()

        X = features_df[FEATURE_COLUMNS].fillna(0).values
        X_scaled = self._scaler.fit_transform(X)

        # Isolation Forest
        if_labels = self._isolation_forest.fit_predict(X_scaled)
        if_scores = self._isolation_forest.decision_function(X_scaled)

        # Local Outlier Factor
        lof_labels = self._lof.fit_predict(X_scaled)

        results = pd.DataFrame(
            {
                "student_id": features_df.index,
                "isolation_forest_score": if_scores,
                "isolation_forest_label": if_labels,  # -1 = anomaly
                "lof_label": lof_labels,               # -1 = anomaly
                "is_anomaly": (if_labels == -1) | (lof_labels == -1),
            }
        )

        anomaly_count = results["is_anomaly"].sum()
        logger.info(
            "Anomaly detection complete: %d anomalies out of %d students",
            anomaly_count,
            len(results),
        )
        return results

    def get_flagged_students(
        self, features_df: Optional[pd.DataFrame] = None
    ) -> list[str]:
        """Return student IDs flagged as anomalous."""
        results = self.detect(features_df)
        if results.empty:
            return []
        return results[results["is_anomaly"]]["student_id"].tolist()
