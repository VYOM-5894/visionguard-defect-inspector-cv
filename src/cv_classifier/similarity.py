"""FAISS cosine-similarity index over 576-dim MobileNetV3 defect embeddings."""

from dataclasses import dataclass
from typing import Any

import faiss
import numpy as np


@dataclass(frozen=True)
class SimilarMatch:
    """Single nearest-neighbor visual match returned from the reference index."""

    ref_id: int
    class_name: str
    similarity: float


class VisualSimilarityIndex:
    """Exact inner-product FAISS index over L2-normalized image embeddings."""

    def __init__(self, dim: int = 576) -> None:
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.metadata: list[dict[str, Any]] = []

    def add_batch(self, embeddings: np.ndarray, labels: list[str]) -> None:
        """Normalize embeddings to unit length and insert into the FAISS index."""
        vecs = np.asarray(embeddings, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[1] != self.dim:
            raise ValueError(f"Expected embeddings of shape (N, {self.dim}), got {vecs.shape}")
        if len(labels) != len(vecs):
            raise ValueError("labels length must match number of embedding rows")

        faiss.normalize_L2(vecs)
        start_id = len(self.metadata)
        self.index.add(vecs)
        for offset, class_name in enumerate(labels):
            self.metadata.append({"ref_id": start_id + offset, "class_name": class_name})

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[SimilarMatch]:
        """Return top-k visually closest reference samples sorted by cosine similarity."""
        if self.index.ntotal == 0:
            return []

        q = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(q)
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q, k)

        matches: list[SimilarMatch] = []
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0:
                continue
            meta = self.metadata[int(idx)]
            matches.append(
                SimilarMatch(
                    ref_id=int(meta["ref_id"]),
                    class_name=str(meta["class_name"]),
                    similarity=round(float(score), 4),
                )
            )
        return matches
