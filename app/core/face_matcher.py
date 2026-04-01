"""Face matching — compare embeddings to identify students."""

from typing import List, Optional, Tuple

import numpy as np

from app import config


class FaceMatcher:
    """Compares face embeddings against a gallery of known encodings."""

    def __init__(
        self,
        known_encodings: Optional[dict[str, np.ndarray]] = None,
        threshold: float = config.MATCH_THRESHOLD,
        metric: str = config.MATCH_METRIC,
    ) -> None:
        """
        Args:
            known_encodings: Dict mapping student_id -> 128-d embedding.
            threshold: Maximum distance to accept as a match.
            metric: Distance metric — "l2" or "cosine".
        """
        self._known: dict[str, np.ndarray] = known_encodings or {}
        self._threshold = threshold
        self._metric = metric

    def register(self, student_id: str, encoding: np.ndarray) -> None:
        """Add or update a student's face encoding in the gallery."""
        self._known[student_id] = encoding

    def load_gallery(self, encodings: dict[str, np.ndarray]) -> None:
        """Bulk-load a gallery of known encodings."""
        self._known.update(encodings)

    def _distance(self, a: np.ndarray, b: np.ndarray) -> float:
        if self._metric == "cosine":
            dot = np.dot(a, b)
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            if norm == 0:
                return float("inf")
            return 1.0 - (dot / norm)
        # Default: L2 (Euclidean)
        return float(np.linalg.norm(a - b))

    def match(
        self, query_encoding: np.ndarray
    ) -> Tuple[Optional[str], float]:
        """Find the closest matching student for a query embedding.

        Args:
            query_encoding: 128-d face embedding to look up.

        Returns:
            (student_id, distance) if a match is found within threshold,
            otherwise (None, best_distance).
        """
        if not self._known:
            return None, float("inf")

        best_id: Optional[str] = None
        best_dist = float("inf")

        for student_id, known_enc in self._known.items():
            dist = self._distance(query_encoding, known_enc)
            if dist < best_dist:
                best_dist = dist
                best_id = student_id

        if best_dist <= self._threshold:
            return best_id, best_dist
        return None, best_dist

    def match_top_k(
        self, query_encoding: np.ndarray, k: int = 5
    ) -> List[Tuple[str, float]]:
        """Return the top-k closest students sorted by distance."""
        distances = [
            (sid, self._distance(query_encoding, enc))
            for sid, enc in self._known.items()
        ]
        distances.sort(key=lambda x: x[1])
        return distances[:k]
