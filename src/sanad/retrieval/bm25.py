"""Okapi BM25 over an inverted index, with Arabic-aware analysis.

Scoring follows Robertson & Zaragoza (2009) with the non-negative IDF used by Lucene:

    idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    score(q, d) = sum over query terms t of
                  idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))

Repeated query terms count once per occurrence, as in Lucene's default query parser.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from sanad.analysis import Analyzer, AnalyzerConfig
from sanad.data.schema import Passage
from sanad.retrieval.base import ScoredPassage

__all__ = ["BM25Config", "BM25Retriever"]


class BM25Config(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    k1: float = Field(default=1.5, ge=0.0)
    b: float = Field(default=0.75, ge=0.0, le=1.0)
    analyzer: AnalyzerConfig = Field(default_factory=AnalyzerConfig)


class BM25Retriever:
    """In-memory BM25. Indexing is O(total tokens); a query touches only its terms' postings."""

    def __init__(self, config: BM25Config | None = None, *, name: str = "bm25") -> None:
        self.config = config or BM25Config()
        self.analyzer = Analyzer(self.config.analyzer)
        self._name = name
        self._ids: list[str] = []
        self._doc_len: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._idf: dict[str, float] = {}
        self._avgdl = 0.0

    @property
    def name(self) -> str:
        return self._name

    def index(self, passages: Sequence[Passage]) -> None:
        postings: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
        self._ids = []
        self._doc_len = []
        for doc_idx, passage in enumerate(passages):
            terms = self.analyzer(
                f"{passage.title} {passage.text}" if passage.title else passage.text
            )
            self._ids.append(passage.id)
            self._doc_len.append(len(terms))
            for term, tf in Counter(terms).items():
                postings[term].append((doc_idx, tf))
        n_docs = len(self._ids)
        self._postings = dict(postings)
        self._avgdl = sum(self._doc_len) / n_docs if n_docs else 0.0
        self._idf = {
            term: math.log(1.0 + (n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self._postings.items()
        }

    def score_terms(self, query_terms: Sequence[str]) -> dict[int, float]:
        """Accumulate BM25 scores per document index for already-analyzed query terms."""
        k1, b = self.config.k1, self.config.b
        avgdl = self._avgdl or 1.0
        scores: defaultdict[int, float] = defaultdict(float)
        for term in query_terms:
            plist = self._postings.get(term)
            if plist is None:
                continue
            idf = self._idf[term]
            for doc_idx, tf in plist:
                norm = k1 * (1.0 - b + b * self._doc_len[doc_idx] / avgdl)
                scores[doc_idx] += idf * tf * (k1 + 1.0) / (tf + norm)
        return scores

    def search(self, query: str, k: int) -> list[ScoredPassage]:
        if not self._ids:
            raise RuntimeError("BM25Retriever.search called before index()")
        scores = self.score_terms(self.analyzer(query))
        # Highest score first; ties broken by corpus order for determinism.
        top = heapq.nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))
        return [ScoredPassage(self._ids[i], s) for i, s in top]

    def search_many(self, queries: Sequence[str], k: int) -> list[list[ScoredPassage]]:
        return [self.search(q, k) for q in queries]

    @property
    def vocabulary_size(self) -> int:
        return len(self._postings)
