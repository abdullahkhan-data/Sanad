from __future__ import annotations

import contextlib
from collections.abc import Sequence

import numpy as np
import pytest

from sanad.data import Passage, load_fixture
from sanad.embeddings import EmbedderConfig, HashingEmbedder, l2_normalize, make_embedder
from sanad.retrieval import BM25Retriever, ScoredPassage
from sanad.retrieval.dense import DenseRetriever
from sanad.retrieval.factory import (
    BM25RetrieverConfig,
    DenseRetrieverConfig,
    HybridRetrieverConfig,
    build_retriever,
)
from sanad.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion, weighted_fusion
from sanad.retrieval.rerank import RerankingRetriever
from sanad.vectorstores import (
    InMemoryVectorStore,
    VectorStore,
    VectorStoreConfig,
    make_vector_store,
)

VECS = l2_normalize(np.array([[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32))
IDS = ["a", "b", "c", "d"]
QUERY = l2_normalize(np.array([[1, 0.05, 0]], dtype=np.float32))


def _stores() -> list[VectorStore]:
    stores: list[VectorStore] = [InMemoryVectorStore()]
    for kind in ("faiss", "qdrant"):
        with contextlib.suppress(ImportError):
            stores.append(make_vector_store(VectorStoreConfig(kind=kind, collection="t")))
    return stores


@pytest.mark.parametrize("store", _stores(), ids=lambda s: s.name)
def test_vector_stores_agree(store: VectorStore) -> None:
    assert isinstance(store, VectorStore)
    assert store.search(QUERY, 2) == [[]]
    store.add(IDS[:2], VECS[:2])
    store.add(IDS[2:], VECS[2:])
    assert len(store) == 4
    hits = store.search(QUERY, 3)[0]
    assert [h[0] for h in hits] == ["a", "b", "c"]
    expected = (QUERY @ VECS.T)[0]
    assert [h[1] for h in hits] == pytest.approx([expected[0], expected[1], expected[2]], abs=1e-5)


def test_store_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="expected 2 vectors"):
        InMemoryVectorStore().add(["a", "b"], VECS[:1])


def test_hashing_embedder_properties() -> None:
    embedder = HashingEmbedder(dim=256)
    m = embedder.embed_documents(["الرياض عاصمة السعودية", "الرِّياض", ""])
    assert m.shape == (3, 256)
    assert m.dtype == np.float32
    assert np.allclose(np.linalg.norm(m[:2], axis=1), 1.0)
    assert not m[2].any()  # empty text stays a zero vector
    assert np.allclose(embedder.embed_queries(["الرياض"]), embedder.embed_documents(["الرِّياض"]))
    assert embedder.name == "hashing-256"
    assert isinstance(make_embedder(EmbedderConfig(kind="hashing", dim=64)), HashingEmbedder)


def test_dense_retriever_on_fixture() -> None:
    dataset = load_fixture()
    retriever = DenseRetriever(HashingEmbedder())
    with pytest.raises(RuntimeError, match="before index"):
        retriever.search("x", 1)
    retriever.index(dataset.passages)
    with pytest.raises(RuntimeError, match="twice"):
        retriever.index(dataset.passages)
    assert retriever.search("عاصمة السعودية", 1)[0].passage_id == "p01"
    assert retriever.name == "dense:hashing-512"


# --------------------------------------------------------------------------- fusion

A = [ScoredPassage("x", 9.0), ScoredPassage("y", 5.0), ScoredPassage("z", 1.0)]
B = [ScoredPassage("y", 0.9), ScoredPassage("w", 0.8)]


def test_rrf_hand_computed() -> None:
    fused = reciprocal_rank_fusion([A, B], k=4, rrf_k=60)
    assert [h.passage_id for h in fused] == ["y", "x", "w", "z"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)
    weighted = reciprocal_rank_fusion([A, B], k=1, weights=[1.0, 0.0])  # B ignored: x first
    assert weighted[0].passage_id == "x"
    with pytest.raises(ValueError, match="one weight"):
        reciprocal_rank_fusion([A, B], k=1, weights=[1.0])


def test_weighted_fusion_min_max() -> None:
    fused = weighted_fusion([A, B], k=4, weights=[0.5, 0.5])
    # x: 0.5*1; y: 0.5*0.5 + 0.5*1 = 0.75; z: 0; w: 0.5*0
    assert [h.passage_id for h in fused] == ["y", "x", "z", "w"]
    assert fused[0].score == pytest.approx(0.75)
    assert weighted_fusion([[ScoredPassage("q", 3.0)], []], k=2)[0].score == pytest.approx(0.5)
    with pytest.raises(ValueError, match="one weight"):
        weighted_fusion([A], k=1, weights=[1.0, 2.0])


def test_hybrid_retriever_and_factory() -> None:
    dataset = load_fixture()
    config = HybridRetrieverConfig(
        retrievers=(
            BM25RetrieverConfig(),
            DenseRetrieverConfig(embedder=EmbedderConfig(kind="hashing")),
        ),
        fusion="weighted",
        weights=(0.7, 0.3),
    )
    retriever = build_retriever(config)
    assert isinstance(retriever, HybridRetriever)
    retriever.index(dataset.passages)
    assert retriever.search("ما مساحة الربع الخالي", 3)[0].passage_id == "p13"
    assert retriever.name == "hybrid-weighted(bm25+dense:hashing-512)"
    with pytest.raises(ValueError, match="at least one"):
        HybridRetriever([])
    raw = build_retriever(BM25RetrieverConfig.raw())
    assert raw.name == "bm25-raw"


class ReverseReranker:
    """Scores passages by length, so reranking visibly changes the order."""

    @property
    def name(self) -> str:
        return "by-length"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(len(t)) for t in texts]


def test_reranking_retriever() -> None:
    passages = [Passage(id="s", text="قط"), Passage(id="l", text="قط " + "كلام " * 20)]
    base = BM25Retriever()
    reranked = RerankingRetriever(base, ReverseReranker(), candidate_k=5)
    reranked.index(passages)
    assert base.search("قط", 2)[0].passage_id == "s"
    assert [h.passage_id for h in reranked.search("قط", 2)] == ["l", "s"]
    assert reranked.name == "bm25+rerank:by-length"
