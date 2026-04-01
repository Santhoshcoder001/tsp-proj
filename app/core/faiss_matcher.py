"""FAISS-accelerated face matching for fast nearest-neighbor search."""

import logging
from typing import List, Optional, Tuple

import faiss
import numpy as np

from app import config

logger = logging.getLogger(__name__)


class FAISSMatcher:
    """Face matcher using FAISS for sub-millisecond search over large galleries."""

    def __init__(
        self,
        dimension: int = config.EMBEDDING_DIM,
        threshold: float = config.MATCH_THRESHOLD,
    ) -> None:
        self._dimension = dimension
        self._threshold = threshold
        self._index = faiss.IndexFlatL2(dimension)
        self._id_map: list[str] = []  # Maps FAISS internal index → student_id

    @property
    def size(self) -> int:
        return self._index.ntotal

    def register(self, student_id: str, encoding: np.ndarray) -> None:
        """Add a single student encoding to the FAISS index."""
        vec = encoding.astype(np.float32).reshape(1, -1)
        if student_id in self._id_map:
            # Replace: rebuild index without old entry, then add new
            idx = self._id_map.index(student_id)
            self._rebuild_without(idx)
        self._index.add(vec)
        self._id_map.append(student_id)

    def load_gallery(self, encodings: dict[str, np.ndarray]) -> None:
        """Bulk-load a gallery of encodings into FAISS."""
        if not encodings:
            return
        ids = list(encodings.keys())
        vectors = np.array(
            [encodings[sid].astype(np.float32) for sid in ids]
        )
        self._index.reset()
        self._id_map.clear()
        self._index.add(vectors)
        self._id_map.extend(ids)
        logger.info("FAISS index loaded with %d encodings", len(ids))

    def match(
        self, query_encoding: np.ndarray
    ) -> Tuple[Optional[str], float]:
        """Find the closest match using FAISS L2 search.

        Args:
            query_encoding: 128-d face embedding.

        Returns:
            (student_id, distance) if within threshold, else (None, distance).
        """
        if self._index.ntotal == 0:
            return None, float("inf")

        query = query_encoding.astype(np.float32).reshape(1, -1)
        distances, indices = self._index.search(query, 1)

        dist = float(distances[0][0])
        # FAISS IndexFlatL2 returns squared L2, so take sqrt
        dist = float(np.sqrt(dist))
        idx = int(indices[0][0])

        if idx < 0 or dist > self._threshold:
            return None, dist

        return self._id_map[idx], dist

    def match_top_k(
        self, query_encoding: np.ndarray, k: int = 5
    ) -> List[Tuple[str, float]]:
        """Return top-k closest students."""
        if self._index.ntotal == 0:
            return []

        k = min(k, self._index.ntotal)
        query = query_encoding.astype(np.float32).reshape(1, -1)
        distances, indices = self._index.search(query, k)

        results = []
        for i in range(k):
            idx = int(indices[0][i])
            dist = float(np.sqrt(float(distances[0][i])))
            if idx >= 0:
                results.append((self._id_map[idx], dist))
        return results

    def _rebuild_without(self, remove_idx: int) -> None:
        """Rebuild index excluding one entry."""
        if self._index.ntotal <= 1:
            self._index.reset()
            self._id_map.clear()
            return

        all_vectors = faiss.rev_swig_ptr(
            self._index.get_xb(), self._index.ntotal * self._dimension
        ).reshape(-1, self._dimension).copy()

        keep_mask = np.ones(len(self._id_map), dtype=bool)
        keep_mask[remove_idx] = False

        self._index.reset()
        self._index.add(all_vectors[keep_mask])
        self._id_map = [
            sid for i, sid in enumerate(self._id_map) if keep_mask[i]
        ]
