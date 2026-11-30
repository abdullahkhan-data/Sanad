"""Declarative retriever configuration (YAML-friendly) and construction."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from sanad.analysis import AnalyzerConfig
from sanad.embeddings import Embedder, EmbedderConfig, make_embedder
from sanad.normalize import NormalizationConfig
from sanad.retrieval.base import Retriever
from sanad.retrieval.bm25 import BM25Config, BM25Retriever
from sanad.retrieval.dense import DenseRetriever
from sanad.retrieval.hybrid import HybridRetriever
from sanad.retrieval.rerank import CrossEncoderReranker, Reranker, RerankingRetriever
from sanad.vectorstores import VectorStoreConfig, make_vector_store

__all__ = [
    "BM25RetrieverConfig",
    "DenseRetrieverConfig",
    "HybridRetrieverConfig",
    "RerankerConfig",
    "RetrieverConfig",
    "build_retriever",
]


class _Base(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str | None = None
    """Label used in results; defaults to a name derived from the configuration."""


class BM25RetrieverConfig(_Base):
    kind: Literal["bm25"] = "bm25"
    k1: float = 1.5
    b: float = 0.75
    analyzer: AnalyzerConfig = Field(default_factory=AnalyzerConfig)

    @classmethod
    def raw(cls, name: str = "bm25-raw") -> BM25RetrieverConfig:
        """BM25 with whitespace-level tokenization only: no normalization or stemming."""
        analyzer = AnalyzerConfig(
            normalization=NormalizationConfig.none(), strip_definite_article=False
        )
        return cls(name=name, analyzer=analyzer)


class DenseRetrieverConfig(_Base):
    kind: Literal["dense"] = "dense"
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)


class RerankerConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    candidate_k: int = Field(default=20, gt=0)
    device: str = "cpu"
    max_length: int = Field(default=512, gt=0)
    """Token limit per (query, passage) pair; lower is faster on CPU."""


class HybridRetrieverConfig(_Base):
    kind: Literal["hybrid"] = "hybrid"
    retrievers: tuple[BM25RetrieverConfig | DenseRetrieverConfig, ...] = Field(min_length=1)
    fusion: Literal["rrf", "weighted"] = "rrf"
    weights: tuple[float, ...] | None = None
    rrf_k: int = Field(default=60, gt=0)
    candidate_k: int = Field(default=50, gt=0)


RetrieverConfig = Annotated[
    BM25RetrieverConfig | DenseRetrieverConfig | HybridRetrieverConfig, Field(discriminator="kind")
]


@lru_cache(maxsize=4)
def _cached_embedder(config: EmbedderConfig) -> Embedder:
    """Model weights are loaded once per process, however many retrievers share them."""
    return make_embedder(config)


@lru_cache(maxsize=2)
def _cached_reranker(
    model_name: str, device: str, max_length: int
) -> Reranker:  # pragma: no cover - needs model
    return CrossEncoderReranker(model_name, device=device, max_length=max_length)


def build_retriever(
    config: RetrieverConfig, *, reranker: RerankerConfig | None = None
) -> Retriever:
    """Construct an (unindexed) retriever, optionally wrapped by a cross-encoder reranker."""
    retriever: Retriever
    if isinstance(config, BM25RetrieverConfig):
        retriever = BM25Retriever(
            BM25Config(k1=config.k1, b=config.b, analyzer=config.analyzer),
            name=config.name or "bm25",
        )
    elif isinstance(config, DenseRetrieverConfig):
        retriever = DenseRetriever(
            _cached_embedder(config.embedder), make_vector_store(config.store), name=config.name
        )
    else:
        retriever = HybridRetriever(
            [build_retriever(child) for child in config.retrievers],
            fusion=config.fusion,
            weights=config.weights,
            rrf_k=config.rrf_k,
            candidate_k=config.candidate_k,
            name=config.name,
        )
    if reranker is None:
        return retriever
    return RerankingRetriever(  # pragma: no cover - needs model weights
        retriever,
        _cached_reranker(reranker.model_name, reranker.device, reranker.max_length),
        candidate_k=reranker.candidate_k,
    )
