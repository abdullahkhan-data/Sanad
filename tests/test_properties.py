"""Property-based tests for invariants that must hold for any input."""

from __future__ import annotations

import string

from hypothesis import given, settings
from hypothesis import strategies as st

from sanad.normalize import ArabicNormalizer, NormalizationConfig
from sanad.retrieval import ScoredPassage, mrr, ndcg_at_k, recall_at_k
from sanad.retrieval.hybrid import reciprocal_rank_fusion
from sanad.stats import cohen_kappa, wilson_interval

ARABIC = "".join(chr(c) for c in range(0x0621, 0x0653)) + "ـًٌٍَُِّْٰ٠١٢٣٤٥٦٧٨٩ﻻ"
arabic_text = st.text(
    alphabet=ARABIC + string.ascii_letters + string.digits + " \t\n.,؟", max_size=80
)
ids = st.lists(st.sampled_from(list("abcdefghij")), unique=True, max_size=10)


@given(arabic_text, st.booleans(), st.booleans())
def test_normalization_is_idempotent(text: str, hamza: bool, nfkc: bool) -> None:
    norm = ArabicNormalizer(NormalizationConfig(unify_hamza_carriers=hamza, unicode_nfkc=nfkc))
    once = norm(text)
    assert norm(once) == once


@given(arabic_text)
def test_normalized_text_has_no_diacritics_or_tatweel(text: str) -> None:
    out = ArabicNormalizer()(text)
    assert not any(0x064B <= ord(ch) <= 0x065F or ch == "ـ" for ch in out)
    assert not any(ch in "أإآىة٠١٢٣٤٥٦٧٨٩" for ch in out)


@given(
    ids, st.lists(st.sampled_from(list("abcdefghij")), min_size=1, unique=True), st.integers(1, 12)
)
def test_metrics_are_bounded(ranked: list[str], relevant: list[str], k: int) -> None:
    for value in (
        recall_at_k(ranked, relevant, k),
        mrr(ranked, relevant, k),
        ndcg_at_k(ranked, relevant, k),
    ):
        assert 0.0 <= value <= 1.0


@given(st.lists(st.sampled_from(list("abcdefghij")), min_size=1, unique=True), st.integers(1, 10))
def test_perfect_ranking_scores_one(relevant: list[str], k: int) -> None:
    if k >= len(relevant):
        assert ndcg_at_k(relevant, relevant, k) == 1.0
        assert recall_at_k(relevant, relevant, k) == 1.0
    assert mrr(relevant, relevant) == 1.0


rankings = st.lists(
    ids.map(lambda xs: [ScoredPassage(x, 1.0 / (i + 1)) for i, x in enumerate(xs)]),
    min_size=1,
    max_size=4,
)


@settings(max_examples=200)
@given(rankings, st.integers(1, 15))
def test_rrf_properties(lists: list[list[ScoredPassage]], k: int) -> None:
    fused = reciprocal_rank_fusion(lists, k)
    union = {h.passage_id for r in lists for h in r}
    ids_out = [h.passage_id for h in fused]
    assert len(ids_out) == len(set(ids_out)) == min(k, len(union))
    assert set(ids_out) <= union
    scores = [h.score for h in fused]
    assert scores == sorted(scores, reverse=True)
    # Order of the input rankings does not change the fused scores.
    reverse = {h.passage_id: h.score for h in reciprocal_rank_fusion(lists[::-1], k)}
    for h in fused:
        if h.passage_id in reverse:
            assert abs(reverse[h.passage_id] - h.score) < 1e-12
    # A document ranked first everywhere it appears and present in every list wins.
    firsts = {r[0].passage_id for r in lists if r}
    if len(firsts) == 1 and all(r for r in lists):
        assert fused[0].passage_id == firsts.pop()


@given(st.lists(st.sampled_from("xy"), min_size=1, max_size=30))
def test_kappa_with_itself_is_one(labels: list[str]) -> None:
    assert cohen_kappa(labels, labels) == 1.0


@given(st.integers(1, 500), st.data())
def test_wilson_interval_contains_estimate(n: int, data: st.DataObject) -> None:
    k = data.draw(st.integers(0, n))
    est = wilson_interval(k, n)
    assert 0.0 <= est.low <= est.value <= est.high <= 1.0
