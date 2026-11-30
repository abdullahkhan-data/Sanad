"""The reference Arabic RAG pipeline: query processing, retrieval, guardrails, grounded generation.

Every stage is a protocol, so any stage can be swapped (a different retriever, vector store,
reranker or LLM endpoint) without touching the others. The same pipeline object is used by the
benchmark tracks, the improvement-ladder experiment and the HTTP service.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sanad.data.schema import Passage
from sanad.llm.client import ChatClient, LLMConfig
from sanad.pipeline.arabizi import CorpusVocabulary
from sanad.pipeline.chunking import ChunkerConfig, chunk_corpus, make_chunker
from sanad.pipeline.generation import REFUSAL, GroundedGenerator
from sanad.pipeline.guardrails import GuardMode, GuardReport, InputGuard, OutputGuard
from sanad.pipeline.query import (
    ArabiziToArabic,
    DialectToMSA,
    LegacyArabiziToArabic,
    LLMQueryRewriter,
    QueryProcessor,
    QueryProcessorConfig,
    run_processors,
)
from sanad.retrieval.base import Retriever, ScoredPassage
from sanad.retrieval.factory import (
    BM25RetrieverConfig,
    RerankerConfig,
    RetrieverConfig,
    build_retriever,
)
from sanad.tracing import span

__all__ = ["PipelineConfig", "RagAnswer", "RagPipeline", "build_pipeline"]


class PipelineConfig(BaseModel):
    """Declarative description of a pipeline; loaded from YAML by the CLI and the service."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunker: ChunkerConfig = Field(default_factory=ChunkerConfig)
    retriever: RetrieverConfig = Field(default_factory=BM25RetrieverConfig)
    reranker: RerankerConfig | None = None
    query_processors: tuple[QueryProcessorConfig, ...] = ()
    top_k: int = Field(default=4, gt=0)
    min_score: float | None = None
    """Refuse without calling the LLM when the best retrieval score is below this value."""
    input_guard: bool = True
    output_guard: bool = True
    output_guard_mode: GuardMode = "flag"
    """``flag`` returns the answer with the guard findings; ``block`` refuses instead."""
    min_grounding_overlap: float = Field(default=0.5, ge=0.0, le=1.0)
    llm: LLMConfig = Field(default_factory=LLMConfig)


@dataclass
class RagAnswer:
    question: str
    query: str
    """The query actually sent to the retriever after processing."""
    answer: str
    citations: list[str]
    refused: bool
    contexts: list[Passage]
    retrieved: list[ScoredPassage]
    guard: GuardReport
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "query": self.query,
            "answer": self.answer,
            "citations": self.citations,
            "refused": self.refused,
            "contexts": [c.model_dump() for c in self.contexts],
            "retrieved": [{"id": r.passage_id, "score": r.score} for r in self.retrieved],
            "guard": {
                "passed": self.guard.passed,
                "query_flagged": self.guard.query_flagged,
                "dropped_chunks": self.guard.dropped_chunks,
                "invalid_citations": self.guard.invalid_citations,
                "ungrounded_sentences": self.guard.ungrounded_sentences,
                "uncited_sentences": self.guard.uncited_sentences,
                "blocked": self.guard.blocked,
            },
            "timings_ms": self.timings_ms,
        }


class RagPipeline:
    def __init__(
        self,
        retriever: Retriever,
        generator: GroundedGenerator | None = None,
        *,
        query_processors: Sequence[QueryProcessor] = (),
        input_guard: InputGuard | None = None,
        output_guard: OutputGuard | None = None,
        top_k: int = 4,
        min_score: float | None = None,
        output_guard_mode: GuardMode = "flag",
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.query_processors = list(query_processors)
        self.input_guard = input_guard
        self.output_guard = output_guard
        self.top_k = top_k
        self.min_score = min_score
        self.output_guard_mode = output_guard_mode
        self.chunks: dict[str, Passage] = {}
        self.parent: dict[str, str] = {}

    def index(
        self, passages: Sequence[Passage], chunker_config: ChunkerConfig | None = None
    ) -> int:
        """Chunk and index a corpus; returns the number of chunks."""
        chunks, parent = chunk_corpus(passages, make_chunker(chunker_config or ChunkerConfig()))
        self.retriever.index(chunks)
        self.chunks = {c.id: c for c in chunks}
        self.parent = parent
        aware = [p for p in self.query_processors if isinstance(p, ArabiziToArabic)]
        if any(p.use_index_vocabulary for p in aware):
            vocabulary = CorpusVocabulary.from_texts(f"{c.title} {c.text}" for c in chunks)
            for processor in aware:
                processor.use_vocabulary(vocabulary)
        return len(chunks)

    def process_query(self, question: str) -> str:
        return run_processors(question, self.query_processors)

    def retrieve_many(self, questions: Sequence[str], k: int) -> list[list[ScoredPassage]]:
        """Batched retrieval with query processing, for evaluation."""
        return self.retriever.search_many([self.process_query(q) for q in questions], k)

    def answer(self, question: str) -> RagAnswer:
        timings: dict[str, float] = {}
        report = GuardReport()

        def timed(stage: str, start: float) -> None:
            timings[stage] = round((time.perf_counter() - start) * 1000, 2)

        t = time.perf_counter()
        with span("sanad.query_processing"):
            query = self.process_query(question)
        timed("query_processing", t)

        t = time.perf_counter()
        with span("sanad.retrieval", {"top_k": self.top_k}):
            retrieved = self.retriever.search(query, self.top_k)
        timed("retrieval", t)
        contexts = [self.chunks[r.passage_id] for r in retrieved]

        if self.input_guard is not None:
            contexts = self.input_guard.check(question, contexts, report)

        weak = self.min_score is not None and (not retrieved or retrieved[0].score < self.min_score)
        if self.generator is None or weak or not contexts:
            return RagAnswer(
                question, query, REFUSAL, [], True, contexts, retrieved, report, timings
            )

        t = time.perf_counter()
        with span("sanad.generation", {"chunks": len(contexts)}):
            generated = self.generator.generate(question, contexts)
        timed("generation", t)
        if self.output_guard is not None:
            self.output_guard.check(generated, contexts, report)
            if self.output_guard_mode == "block" and not report.passed:
                report.blocked = True
                return RagAnswer(
                    question, query, REFUSAL, [], True, contexts, retrieved, report, timings
                )
        return RagAnswer(
            question,
            query,
            generated.text,
            list(generated.citations),
            generated.refused,
            contexts,
            retrieved,
            report,
            timings,
        )


def _processor(config: QueryProcessorConfig, client: ChatClient | None) -> QueryProcessor:
    if config.kind == "arabizi_to_arabic":
        if config.arabizi_version == "0.1":
            return LegacyArabiziToArabic()
        return ArabiziToArabic(use_index_vocabulary=config.use_index_vocabulary)
    if config.kind == "dialect_to_msa":
        return DialectToMSA()
    if client is None:
        raise ValueError("llm_rewrite needs an LLM client")
    return LLMQueryRewriter(client)


def build_pipeline(config: PipelineConfig, client: ChatClient | None = None) -> RagPipeline:
    """Construct a pipeline from config. Without ``client`` it retrieves but does not generate."""
    return RagPipeline(
        build_retriever(config.retriever, reranker=config.reranker),
        GroundedGenerator(client, max_tokens=config.llm.max_tokens) if client else None,
        query_processors=[_processor(p, client) for p in config.query_processors],
        input_guard=InputGuard() if config.input_guard else None,
        output_guard=OutputGuard(config.min_grounding_overlap) if config.output_guard else None,
        top_k=config.top_k,
        min_score=config.min_score,
        output_guard_mode=config.output_guard_mode,
    )
