"""Second-stage reranking of first-stage candidates."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from sanad.data.schema import Passage
from sanad.retrieval.base import Retriever, ScoredPassage

__all__ = ["CrossEncoderReranker", "Reranker", "RerankingRetriever"]


@runtime_checkable
class Reranker(Protocol):
    @property
    def name(self) -> str: ...

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:  # pragma: no cover - needs the [dense] extra and model weights
    """A sentence-transformers cross-encoder, e.g. a multilingual MiniLM or bge-reranker-v2-m3."""

    def __init__(self, model_name: str, *, device: str = "cpu", max_length: int = 512) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError("Reranking needs: pip install 'sanad[dense]'") from exc
        self.model_name = model_name
        self._model: Any = CrossEncoder(model_name, device=device, max_length=max_length)

    @property
    def name(self) -> str:
        return self.model_name.rsplit("/", 1)[-1]

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self._model.predict([(query, t) for t in texts], show_progress_bar=False)
        return [float(s) for s in scores]


class RerankingRetriever:
    """Retrieve ``candidate_k`` with ``base``, rescore with ``reranker``, return the top ``k``."""

    def __init__(
        self, base: Retriever, reranker: Reranker, *, candidate_k: int = 20, name: str | None = None
    ) -> None:
        self.base = base
        self.reranker = reranker
        self.candidate_k = candidate_k
        self._name = name or f"{base.name}+rerank:{reranker.name}"
        self._text: dict[str, str] = {}

    @property
    def name(self) -> str:
        return self._name

    def index(self, passages: Sequence[Passage]) -> None:
        self.base.index(passages)
        self._text = {p.id: p.text for p in passages}

    def search(self, query: str, k: int) -> list[ScoredPassage]:
        return self.search_many([query], k)[0]

    def search_many(self, queries: Sequence[str], k: int) -> list[list[ScoredPassage]]:
        out: list[list[ScoredPassage]] = []
        for query, candidates in zip(
            queries, self.base.search_many(queries, max(k, self.candidate_k)), strict=True
        ):
            scores = self.reranker.score(query, [self._text[c.passage_id] for c in candidates])
            order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))[:k]
            out.append([ScoredPassage(candidates[i].passage_id, scores[i]) for i in order])
        return out
