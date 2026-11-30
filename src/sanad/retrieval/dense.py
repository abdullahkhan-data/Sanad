"""Dense retrieval: an ``Embedder`` (sanad.embeddings) plus a ``VectorStore``."""

from __future__ import annotations

from collections.abc import Sequence

from sanad.data.schema import Passage
from sanad.embeddings import Embedder
from sanad.retrieval.base import ScoredPassage
from sanad.vectorstores import InMemoryVectorStore, VectorStore

__all__ = ["DenseRetriever"]


class DenseRetriever:
    def __init__(
        self, embedder: Embedder, store: VectorStore | None = None, *, name: str | None = None
    ) -> None:
        self.embedder = embedder
        self.store = store if store is not None else InMemoryVectorStore()
        self._name = name or f"dense:{embedder.name}"

    @property
    def name(self) -> str:
        return self._name

    def index(self, passages: Sequence[Passage]) -> None:
        if len(self.store):
            raise RuntimeError("DenseRetriever.index called twice on the same vector store")
        texts = [f"{p.title}\n{p.text}" if p.title else p.text for p in passages]
        self.store.add([p.id for p in passages], self.embedder.embed_documents(texts))

    def search(self, query: str, k: int) -> list[ScoredPassage]:
        return self.search_many([query], k)[0]

    def search_many(self, queries: Sequence[str], k: int) -> list[list[ScoredPassage]]:
        if not len(self.store):
            raise RuntimeError("DenseRetriever.search called before index()")
        hits = self.store.search(self.embedder.embed_queries(queries), k)
        return [[ScoredPassage(pid, score) for pid, score in row] for row in hits]
