"""Tests for the inverted index, Boolean engine, VSM and evaluator."""

from __future__ import annotations

import math

import pytest

from ir.boolean import BooleanEngine, BooleanQueryError
from ir.data import Document
from ir.evaluate import average_precision, evaluate_run, ndcg_at_k, precision_at_k
from ir.index import InvertedIndex
from ir.tokenize import STOPWORDS, tokenize
from ir.vsm import VectorSpaceRanker


@pytest.fixture()
def index() -> InvertedIndex:
    documents = [
        Document("1", "wing slipstream", "an experimental study of a wing in a propeller slipstream"),
        Document("2", "boundary layer", "boundary layer control and destalling effects"),
        Document("3", "aeroelastic models", "similarity laws for aeroelastic models of aircraft"),
        Document("4", "aircraft structures", "high speed aircraft and wing structures"),
    ]
    return InvertedIndex(documents)


def test_tokenize_removes_stopwords_and_stems():
    tokens = tokenize("The models of the aircraft were flying")
    assert "the" not in tokens
    assert "model" in tokens  # Porter: models -> model
    assert all(token not in STOPWORDS for token in tokens)


def test_index_stores_term_frequencies(index: InvertedIndex):
    assert index.num_docs == 4
    # "wing" appears once in doc 1 and once in doc 4
    assert index.document_frequency("wing") == 2
    postings = index.postings["wing"]
    assert sorted(postings) == [0, 3]


def test_boolean_and(index: InvertedIndex):
    engine = BooleanEngine(index)
    assert engine.search("wing AND slipstream") == ["1"]


def test_boolean_or(index: InvertedIndex):
    engine = BooleanEngine(index)
    assert engine.search("slipstream OR aeroelastic") == ["1", "3"]


def test_boolean_not_and_parentheses(index: InvertedIndex):
    engine = BooleanEngine(index)
    # documents containing "aircraft" but not "aeroelastic"
    assert engine.search("aircraft AND NOT aeroelastic") == ["4"]


def test_boolean_invalid_query(index: InvertedIndex):
    engine = BooleanEngine(index)
    with pytest.raises(BooleanQueryError):
        engine.search("wing AND")
    with pytest.raises(BooleanQueryError):
        engine.search("(wing OR slipstream")


def test_vsm_ranks_exact_match_first(index: InvertedIndex):
    ranker = VectorSpaceRanker(index, scheme="A")
    results = [doc_id for doc_id, _ in ranker.search("aeroelastic models", top_k=4)]
    assert results[0] == "3"


def test_vsm_scores_are_cosine_bounded(index: InvertedIndex):
    for scheme in ("A", "B", "C"):
        ranker = VectorSpaceRanker(index, scheme=scheme)
        for _, score in ranker.search("wing aircraft", top_k=10):
            assert -1e-9 <= score <= 1 + 1e-9


def test_precision_at_k():
    ranked = ["a", "b", "c", "d"]
    relevant = {"a", "c"}
    assert precision_at_k(ranked, relevant, 1) == 1.0
    assert precision_at_k(ranked, relevant, 2) == 0.5
    assert precision_at_k(ranked, relevant, 4) == 0.5


def test_average_precision_matches_hand_calculation():
    # relevant at ranks 1 and 3: AP = (1/1 + 2/3) / 2
    ranked = ["a", "b", "c", "d"]
    relevant = {"a", "c"}
    assert average_precision(ranked, relevant) == pytest.approx((1.0 + 2 / 3) / 2)


def test_average_precision_full_recall_is_one():
    ranked = ["a", "b"]
    relevant = {"a", "b"}
    assert average_precision(ranked, relevant) == pytest.approx(1.0)


def test_ndcg_perfect_ranking_is_one():
    grades = {"a": 3, "b": 2, "c": 0}
    assert ndcg_at_k(["a", "b", "c"], grades, 3) == pytest.approx(1.0)


def test_ndcg_uses_graded_relevance():
    # Linear gains (TREC ndcg_cut convention): ideal order scores 1.0.
    grades = {"a": 3, "b": 1}
    assert ndcg_at_k(["a", "b"], grades, 2) == pytest.approx(1.0)
    swapped = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert ndcg_at_k(["b", "a"], grades, 2) == pytest.approx(swapped)
    assert ndcg_at_k(["b", "a"], grades, 2) < 1.0


def test_evaluate_run_means():
    run = {"1": ["a", "b", "c"]}
    qrels = {"1": {"a": 1, "b": 0}, "2": {}}
    means = evaluate_run(run, qrels, k_values=(2,))
    assert means["queries"] == 1
    assert means["ap"] == pytest.approx(1.0)
