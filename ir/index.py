"""Inverted index with term frequencies.

The original 2020 code stored only ``[document_frequency, posting_list]`` and
threw away per-document term counts (it used ``set(tokens)``), which forced the
ranker to re-read the whole corpus. This index keeps term frequencies so
ranking is a single pass over postings.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from .data import Document
from .tokenize import tokenize


class InvertedIndex:
    """A positional-free inverted index over a list of documents."""

    def __init__(self, documents: list[Document], *, stem: bool = True) -> None:
        self.documents = list(documents)
        self.doc_ids = [document.doc_id for document in self.documents]
        self._stem = stem
        self._analyze = (lambda text: tokenize(text, stem=stem))

        # term -> {doc_index: term_frequency}
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        self.doc_length: list[int] = []
        self.doc_max_tf: list[int] = []
        self.doc_avg_tf: list[float] = []

        self._build()

    def _build(self) -> None:
        for doc_index, document in enumerate(self.documents):
            counts = Counter(self._analyze(document.content))
            length = sum(counts.values())
            self.doc_length.append(length)
            self.doc_max_tf.append(max(counts.values()) if counts else 0)
            self.doc_avg_tf.append(length / len(counts) if counts else 0.0)
            for term, frequency in counts.items():
                self.postings[term][doc_index] = frequency

    # -- statistics -----------------------------------------------------
    @property
    def num_docs(self) -> int:
        return len(self.documents)

    @property
    def vocabulary(self) -> list[str]:
        return list(self.postings)

    @property
    def avg_doc_length(self) -> float:
        return sum(self.doc_length) / self.num_docs if self.documents else 0.0

    def document_frequency(self, term: str) -> int:
        return len(self.postings.get(term, {}))

    def idf(self, term: str) -> float:
        df = self.document_frequency(term)
        return math.log(self.num_docs / df) if df else 0.0

    def docs_for_term(self, term: str) -> set[int]:
        return set(self.postings.get(term, {}))

    def doc_id(self, doc_index: int) -> str:
        return self.doc_ids[doc_index]

    def analyze(self, text: str) -> list[str]:
        return self._analyze(text)

    def term_set(self, text: str) -> set[str]:
        return set(self._analyze(text))

    def stats(self) -> dict[str, float]:
        return {
            "documents": self.num_docs,
            "terms": len(self.postings),
            "postings": sum(len(posting) for posting in self.postings.values()),
            "avg_doc_length": round(self.avg_doc_length, 2),
        }
