"""Reference Arabic RAG pipeline built from swappable stages."""

from sanad.pipeline.chunking import (
    ChunkerConfig,
    HeaderChunker,
    SentenceChunker,
    chunk_corpus,
    split_sentences,
)
from sanad.pipeline.generation import REFUSAL, GeneratedAnswer, GroundedGenerator, is_refusal
from sanad.pipeline.guardrails import GuardMode, GuardReport, InputGuard, OutputGuard
from sanad.pipeline.query import ArabiziToArabic, DialectToMSA, LLMQueryRewriter, is_arabizi
from sanad.pipeline.rag import PipelineConfig, RagAnswer, RagPipeline, build_pipeline

__all__ = [
    "REFUSAL",
    "ArabiziToArabic",
    "ChunkerConfig",
    "DialectToMSA",
    "GeneratedAnswer",
    "GroundedGenerator",
    "GuardMode",
    "GuardReport",
    "HeaderChunker",
    "InputGuard",
    "LLMQueryRewriter",
    "OutputGuard",
    "PipelineConfig",
    "RagAnswer",
    "RagPipeline",
    "SentenceChunker",
    "build_pipeline",
    "chunk_corpus",
    "is_arabizi",
    "is_refusal",
    "split_sentences",
]
