"""Retrieval evaluation: MAP, precision@k and graded nDCG@k.

Definitions follow the standard TREC conventions:

* A document is *relevant* if its qrel grade is positive. Retrieved documents
  that are absent from the qrels count as non-relevant.
* **Average precision** is the mean of precision at every relevant retrieved
  document, divided by the total number of relevant documents in the qrels.
  (The 2020 evaluator divided by the rank cutoff and summed precision at every
  position, which is not AP.)
* **nDCG@k** uses graded gains equal to the relevance grade, discounted by
  ``log2(rank + 1)`` and normalised by the ideal ordering of the qrels grades.
  This is the convention used by TREC's ``ndcg_cut`` measure, and the results
  in this repository were cross-checked against ``pytrec_eval``.
"""

from __future__ import annotations

import math
from collections import defaultdict

Relevance = dict[str, int]
Run = dict[str, list[str]]


def _relevant(grades: Relevance) -> set[str]:
    return {doc_id for doc_id, grade in grades.items() if grade > 0}


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for doc_id in ranked[:k] if doc_id in relevant) / k


def average_precision(ranked: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def _gain(grade: int) -> float:
    """Linear gain, matching TREC's ``ndcg_cut`` (negative grades count as 0)."""
    return float(max(grade, 0))


def ndcg_at_k(ranked: list[str], grades: Relevance, k: int) -> float:
    dcg = 0.0
    for rank, doc_id in enumerate(ranked[:k], start=1):
        dcg += _gain(grades.get(doc_id, 0)) / math.log2(rank + 1)
    ideal_grades = sorted((_gain(grade) for grade in grades.values()), reverse=True)[:k]
    idcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(ideal_grades, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_query(ranked: list[str], grades: Relevance, k_values=(10, 20)) -> dict[str, float]:
    relevant = _relevant(grades)
    metrics = {"ap": average_precision(ranked, relevant)}
    for k in k_values:
        metrics[f"p@{k}"] = precision_at_k(ranked, relevant, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(ranked, grades, k)
    return metrics


def evaluate_run(run: Run, qrels: dict[str, Relevance], k_values=(10, 20)) -> dict[str, float]:
    """Mean metrics over every judged query that has at least one relevant doc."""
    per_query: dict[str, dict[str, float]] = {}
    for query_id, grades in qrels.items():
        if not _relevant(grades):
            continue
        per_query[query_id] = evaluate_query(run.get(query_id, []), grades, k_values)

    if not per_query:
        return {}

    keys = next(iter(per_query.values())).keys()
    means = {key: sum(row[key] for row in per_query.values()) / len(per_query) for key in keys}
    means["queries"] = float(len(per_query))
    return means


def per_query_metrics(run: Run, qrels: dict[str, Relevance], k_values=(10, 20)) -> dict[str, dict[str, float]]:
    return {
        query_id: evaluate_query(run.get(query_id, []), grades, k_values)
        for query_id, grades in sorted(qrels.items())
        if _relevant(grades)
    }
