"""Loading the Cranfield collection (documents, queries and relevance judgments)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "cranfield"


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str

    @property
    def content(self) -> str:
        """Title and body together, which is what gets indexed."""
        return f"{self.title}\n{self.text}"


def load_documents(path: Path | str = DEFAULT_DATA_DIR / "docs.jsonl") -> list[Document]:
    documents = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            documents.append(
                Document(doc_id=str(row["doc_id"]), title=row.get("title", ""), text=row.get("text", ""))
            )
    return documents


def load_queries(path: Path | str = DEFAULT_DATA_DIR / "queries.jsonl") -> dict[str, str]:
    queries: dict[str, str] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            queries[str(row["query_id"])] = row["text"]
    return queries


def load_qrels(path: Path | str = DEFAULT_DATA_DIR / "qrels.tsv") -> dict[str, dict[str, int]]:
    """Load TREC-style qrels: query id -> {doc id -> graded relevance}.

    The Cranfield file contains a few ``-1`` judgments; those are kept as
    written and treated as non-relevant by the evaluator.
    """
    qrels: dict[str, dict[str, int]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            query_id, doc_id, relevance = line.split("\t")
            qrels.setdefault(query_id, {})[doc_id] = int(relevance)
    return qrels
