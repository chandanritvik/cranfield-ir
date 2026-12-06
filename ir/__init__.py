"""A small, self-contained information-retrieval toolkit.

Built around the Cranfield test collection:

* :mod:`ir.index`     -- inverted index with term frequencies
* :mod:`ir.boolean`   -- Boolean query engine (AND / OR / NOT, parentheses)
* :mod:`ir.vsm`       -- vector-space ranking with three TF-IDF weightings
* :mod:`ir.evaluate`  -- MAP, precision@k and graded nDCG

This is a 2026 rebuild of a 2020 Information Retrieval course project; the
original code is preserved under ``legacy/2020-coursework``.
"""

from .data import Document, load_documents, load_qrels, load_queries
from .index import InvertedIndex
from .tokenize import tokenize

__all__ = [
    "Document",
    "InvertedIndex",
    "load_documents",
    "load_qrels",
    "load_queries",
    "tokenize",
]
