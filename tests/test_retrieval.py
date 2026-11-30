from __future__ import annotations

import math

import pytest

from sanad.analysis import AnalyzerConfig
from sanad.data import Passage, load_fixture
from sanad.retrieval import (
    BM25Config,
    BM25Retriever,
    Retriever,
    mrr,
    ndcg_at_k,
    parse_metric,
    recall_at_k,
    score_query,
)

# --------------------------------------------------------------------------- BM25


def _toy_retriever(**kwargs: float) -> BM25Retriever:
    config = BM25Config(analyzer=AnalyzerConfig(strip_definite_article=False), **kwargs)
    retriever = BM25Retriever(config)
    retriever.index(
        [
            Passage(id="d1", text="قط كلب"),
            Passage(id="d2", text="قط قط"),
            Passage(id="d3", text="طائر"),
        ]
    )
    return retriever


def test_bm25_matches_hand_computed_scores() -> None:
    # N=3, df(قط)=2 -> idf = ln(1 + 1.5/2.5) = ln(1.6); |d1|=|d2|=2, avgdl=5/3, k1=1.5, b=0.75.
    # d1: tf=1, norm = 1.5 * (0.25 + 0.75 * 2 / (5/3)) = 1.725 -> idf * 2.5 / 2.725
    # d2: tf=2                                                 -> idf * 5.0 / 3.725
    results = _toy_retriever().search("قط", k=10)
    assert [r.passage_id for r in results] == ["d2", "d1"]
    idf = math.log(1.6)
    assert results[0].score == pytest.approx(idf * 5.0 / 3.725)
    assert results[1].score == pytest.approx(idf * 2.5 / 2.725)


def test_bm25_b_zero_disables_length_normalization() -> None:
    # With b=0 the length term vanishes: score = idf * tf * (k1 + 1) / (tf + k1).
    results = _toy_retriever(b=0.0).search("كلب", k=1)
    idf = math.log(1 + 2.5 / 1.5)
    assert results[0].score == pytest.approx(idf * 2.5 / 2.5)


def test_bm25_ties_break_by_corpus_order() -> None:
    retriever = BM25Retriever()
    retriever.index([Passage(id=f"d{i}", text="نخلة تمر") for i in range(5)])
    assert [r.passage_id for r in retriever.search("نخلة", k=3)] == ["d0", "d1", "d2"]


def test_bm25_unknown_terms_and_errors() -> None:
    retriever = _toy_retriever()
    assert retriever.search("غير موجود", k=5) == []
    assert retriever.vocabulary_size == 3
    with pytest.raises(RuntimeError, match="before index"):
        BM25Retriever().search("x", k=1)


def test_bm25_normalization_makes_spelling_variants_match() -> None:
    retriever = BM25Retriever()
    retriever.index([Passage(id="a", text="المدرسة الابتدائية"), Passage(id="b", text="سوق")])
    assert retriever.search("المَدْرَسَه", k=1)[0].passage_id == "a"
    raw = BM25Retriever(BM25Config(analyzer=AnalyzerConfig.model_validate({
        "normalization": {"strip_diacritics": False, "taa_marbuta_to_haa": False}
    })))  # fmt: skip
    raw.index([Passage(id="a", text="المدرسة الابتدائية"), Passage(id="b", text="سوق")])
    assert raw.search("المَدْرَسَه", k=1) == []


def test_bm25_on_fixture_and_protocol() -> None:
    dataset = load_fixture()
    retriever = BM25Retriever()
    retriever.index(dataset.passages)
    assert isinstance(retriever, Retriever)
    batches = retriever.search_many([q.text for q in dataset.questions], k=1)
    hits = sum(
        b[0].passage_id in q.relevant_ids for b, q in zip(batches, dataset.questions, strict=True)
    )
    assert hits / len(dataset.questions) >= 0.8


# --------------------------------------------------------------------------- metrics

RANKED = ["a", "b", "c", "d"]
RELEVANT = {"b", "d"}


def test_recall_at_k() -> None:
    assert recall_at_k(RANKED, RELEVANT, 1) == 0.0
    assert recall_at_k(RANKED, RELEVANT, 2) == 0.5
    assert recall_at_k(RANKED, RELEVANT, 4) == 1.0
    with pytest.raises(ValueError, match="no relevant"):
        recall_at_k(RANKED, set(), 3)


def test_mrr() -> None:
    assert mrr(RANKED, RELEVANT) == 0.5
    assert mrr(RANKED, RELEVANT, k=1) == 0.0
    assert mrr(RANKED, {"z"}) == 0.0


def test_ndcg_binary_hand_computed() -> None:
    # DCG = 1/log2(3) + 1/log2(5) = 1.061606; IDCG = 1 + 1/log2(3) = 1.630930.
    assert ndcg_at_k(RANKED, RELEVANT, 4) == pytest.approx(1.061606 / 1.630930, rel=1e-6)
    assert ndcg_at_k(["b", "d", "a"], RELEVANT, 2) == pytest.approx(1.0)
    assert ndcg_at_k(RANKED, {"z"}, 4) == 0.0


def test_ndcg_graded_hand_computed() -> None:
    # DCG = 1/1 + 3/log2(4) = 2.5; IDCG = 3/1 + 1/log2(3) = 3.630930.
    assert ndcg_at_k(["a", "b", "c"], {"a": 1.0, "c": 3.0}, 3) == pytest.approx(2.5 / 3.630930)


def test_metric_specs() -> None:
    assert parse_metric("ndcg@10") == ("ndcg", 10)
    for bad in ("ndcg", "map@10", "recall@0", "recall@x"):
        with pytest.raises(ValueError, match="invalid metric"):
            parse_metric(bad)
    assert score_query(RANKED, RELEVANT, "recall@2") == 0.5
    assert score_query(RANKED, RELEVANT, "mrr@10") == 0.5
    assert score_query(["b"], RELEVANT, "ndcg@1") == 1.0
