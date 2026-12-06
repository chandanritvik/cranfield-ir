"""Vector-space ranking with three TF-IDF weightings.

All three schemes weight query and document terms the same way and then use
cosine similarity (both vectors are L2-normalised). The 2020 code normalised
only the query vector, so scores were biased toward long documents; that is
fixed here.

========  ==============================  ================================
Scheme    Term-frequency weight           Inverse document frequency
========  ==============================  ================================
``A``     ``1 + log(tf)``                 ``log(N / df)``
``B``     ``(1 + log tf) / (1 + log avg)``  ``max(0, log((N - df) / df))``
``C``     ``0.5 + 0.5 * tf / max_tf``     ``log(N / df)``
========  ==============================  ================================

For scheme ``B``, ``avg`` is the mean term frequency in that document; for
scheme ``C``, ``max_tf`` is the highest term frequency in that document.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter

from .index import InvertedIndex

SCHEMES = ("A", "B", "C")


class VectorSpaceRanker:
    def __init__(self, index: InvertedIndex, scheme: str = "A") -> None:
        if scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
        self.index = index
        self.scheme = scheme
        # doc_index -> {term: normalised weight}
        self.doc_vectors: dict[int, dict[str, float]] = {}
        self.doc_norms: list[float] = [0.0] * index.num_docs
        self._build_documents()

    # -- weighting ------------------------------------------------------
    def _idf(self, df: int) -> float:
        n = self.index.num_docs
        if df <= 0:
            return 0.0
        if self.scheme == "B":
            if df >= n:
                return 0.0
            return max(0.0, math.log((n - df) / df))
        return math.log(n / df)

    def _tf(self, tf: int, doc_index: int) -> float:
        if self.scheme == "A":
            return 1.0 + math.log(tf)
        if self.scheme == "B":
            avg = self.index.doc_avg_tf[doc_index]
            return (1.0 + math.log(tf)) / (1.0 + math.log(avg)) if avg > 0 else 0.0
        # scheme C
        max_tf = self.index.doc_max_tf[doc_index]
        return 0.5 + 0.5 * tf / max_tf if max_tf > 0 else 0.0

    def _build_documents(self) -> None:
        # Accumulate raw weights, then L2-normalise each document vector.
        raw: dict[int, dict[str, float]] = {}
        for term, postings in self.index.postings.items():
            weight_idf = self._idf(len(postings))
            if weight_idf == 0:
                continue
            for doc_index, tf in postings.items():
                raw.setdefault(doc_index, {})[term] = self._tf(tf, doc_index) * weight_idf

        for doc_index, vector in raw.items():
            norm = math.sqrt(sum(weight * weight for weight in vector.values()))
            self.doc_norms[doc_index] = norm
            if norm:
                self.doc_vectors[doc_index] = {term: weight / norm for term, weight in vector.items()}

    # -- querying -------------------------------------------------------
    def query_vector(self, query: str) -> tuple[dict[str, float], float]:
        counts = Counter(self.index.analyze(query))
        if not counts:
            return {}, 0.0
        total = sum(counts.values())
        max_tf = max(counts.values())
        weights: dict[str, float] = {}
        for term, tf in counts.items():
            df = self.index.document_frequency(term)
            if df == 0:
                continue
            if self.scheme == "A":
                tf_weight = 1.0 + math.log(tf)
            elif self.scheme == "B":
                tf_weight = (1.0 + math.log(tf)) / (1.0 + math.log(total / len(counts)))
            else:
                tf_weight = 0.5 + 0.5 * tf / max_tf
            weights[term] = tf_weight * self._idf(df)
        norm = math.sqrt(sum(weight * weight for weight in weights.values()))
        return weights, norm

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Return ``(doc_id, cosine_similarity)`` ordered by score."""
        weights, query_norm = self.query_vector(query)
        if not weights or query_norm == 0:
            return []

        scores: dict[int, float] = {}
        for term, query_weight in weights.items():
            for doc_index in self.index.postings.get(term, {}):
                doc_weight = self.doc_vectors.get(doc_index, {}).get(term)
                if doc_weight:
                    scores[doc_index] = scores.get(doc_index, 0.0) + query_weight * doc_weight

        ranked = [
            (self.index.doc_id(doc_index), score / query_norm)
            for doc_index, score in scores.items()
            if score > 0
        ]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked[:top_k]

    def search_all(self, queries: dict[str, str], top_k: int = 1000) -> dict[str, list[str]]:
        return {query_id: [doc_id for doc_id, _ in self.search(text, top_k)] for query_id, text in queries.items()}
