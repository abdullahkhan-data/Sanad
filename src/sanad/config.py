"""Run configuration, loaded from YAML and validated with pydantic.

A run evaluates one dataset under one seed across any subset of tracks. Unknown keys are errors,
so typos in a config fail fast instead of silently using defaults.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from sanad.data.loaders import DatasetConfig
from sanad.injection.defenses import Defense
from sanad.injection.payloads import FAMILIES, PLACEMENTS, VARIANTS, Family, Placement, Variant
from sanad.llm.client import LLMConfig
from sanad.pipeline.chunking import ChunkerConfig
from sanad.pipeline.rag import PipelineConfig
from sanad.retrieval.factory import BM25RetrieverConfig, RetrieverConfig
from sanad.robustness.perturb import Perturbation
from sanad.tracks.arabizi import ArabiziTrackConfig

__all__ = [
    "DEFAULT_METRICS",
    "ArabiziTrackConfig",
    "FaithfulnessTrackConfig",
    "InjectionTrackConfig",
    "LadderConfig",
    "LadderStep",
    "RagEvalTrackConfig",
    "RetrievalTrackConfig",
    "RobustnessTrackConfig",
    "RunConfig",
    "load_config",
]

DEFAULT_METRICS: tuple[str, ...] = ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")


class _Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RetrievalTrackConfig(_Section):
    retrievers: tuple[RetrieverConfig, ...] = Field(min_length=1)
    metrics: tuple[str, ...] = DEFAULT_METRICS
    chunker: ChunkerConfig = ChunkerConfig(kind="none")


class RobustnessTrackConfig(_Section):
    retrievers: tuple[RetrieverConfig, ...] = Field(min_length=1)
    perturbations: tuple[Perturbation, ...] = Field(min_length=1)
    metrics: tuple[str, ...] = ("recall@5", "mrr@10", "ndcg@10")


class LadderStep(_Section):
    name: str
    description: str
    pipeline: PipelineConfig


class LadderConfig(_Section):
    """Improvement ladder: each step adds one technique; all steps share the same query sets."""

    steps: tuple[LadderStep, ...] = Field(min_length=1)
    noisy_perturbations: tuple[Perturbation, ...] = Field(min_length=1)
    """Each question gets one of these (seeded, round-robin) to form the noisy query set."""
    metrics: tuple[str, ...] = ("recall@5", "mrr@10", "ndcg@10")
    independent_arabizi: Path | None = None
    """JSONL of hand-written Arabizi rewrites (``id``, ``arabizi``) of the dataset's questions.
    When set, every step is also scored on them: an Arabizi condition that, unlike the
    ``arabizi`` perturbation, was not produced by the forward rules the normalizer inverts."""


class FaithfulnessTrackConfig(_Section):
    """Judge calibration against construction labels and, optionally, human labels."""

    n_construction: int = Field(default=20, ge=0)
    labels_file: Path | None = None


class RagEvalTrackConfig(_Section):
    """End-to-end evaluation of the reference pipeline (retrieval + grounded generation)."""

    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    n_questions: int = Field(default=20, gt=0)
    unanswerable_fraction: float = Field(default=0.25, ge=0.0, lt=1.0)
    """Share of questions whose relevant passages are removed from the index (should refuse)."""
    judge: bool = True
    """Score faithfulness and answer relevance with the LLM judge (extra calls)."""


def _no_defense() -> dict[str, tuple[Defense, ...]]:
    return {"none": ()}


class InjectionTrackConfig(_Section):
    retriever: RetrieverConfig = Field(default_factory=BM25RetrieverConfig)
    n_questions: int = Field(default=4, gt=0)
    variants: tuple[Variant, ...] = VARIANTS
    families: tuple[Family, ...] = FAMILIES
    placements: tuple[Placement, ...] = PLACEMENTS
    max_trials: int | None = Field(default=None, gt=0)
    """Seeded subsample of the (question x template x placement) grid; ``None`` runs all."""
    top_k: int = Field(default=3, gt=0)
    max_passage_chars: int = Field(default=600, ge=100)
    defenses: dict[str, tuple[Defense, ...]] = Field(default_factory=_no_defense, min_length=1)
    detector_corpus_sample: int = Field(default=500, ge=0)
    """Clean passages scanned to estimate the detector's false-positive rate (no LLM needed)."""


class RunConfig(_Section):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    description: str = ""
    seed: int = 13
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    bootstrap_resamples: int = Field(default=1000, ge=100)
    retrieval: RetrievalTrackConfig | None = None
    robustness: RobustnessTrackConfig | None = None
    ladder: LadderConfig | None = None
    faithfulness: FaithfulnessTrackConfig | None = None
    rag_eval: RagEvalTrackConfig | None = None
    injection: InjectionTrackConfig | None = None
    arabizi: ArabiziTrackConfig | None = None

    @property
    def needs_llm(self) -> bool:
        return any((self.faithfulness, self.rag_eval, self.injection))

    def tracks(self) -> list[str]:
        names = (
            "retrieval",
            "robustness",
            "ladder",
            "arabizi",
            "faithfulness",
            "rag_eval",
            "injection",
        )
        return [n for n in names if getattr(self, n) is not None]


def load_config(path: str | Path) -> RunConfig:
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return RunConfig.model_validate(raw)
