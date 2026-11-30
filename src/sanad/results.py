"""Result schema: everything a run produces, plus the metadata needed to reproduce it."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess  # nosec B404
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sanad import __version__
from sanad.faithfulness.calibration import AgreementReport
from sanad.stats import Estimate
from sanad.tracks.arabizi import ArabiziResult

__all__ = [
    "FaithfulnessResult",
    "InjectionResult",
    "LadderResult",
    "LadderRow",
    "RagEvalResult",
    "RetrievalResult",
    "RobustnessResult",
    "RunMetadata",
    "RunResult",
    "collect_metadata",
    "load_result",
]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunMetadata(_Model):
    run_name: str
    sanad_version: str
    python: str
    platform: str
    packages: dict[str, str]
    git_sha: str | None
    git_dirty: bool | None
    timestamp_utc: str
    seed: int
    config_sha256: str
    dataset: dict[str, Any]
    models: dict[str, str] = Field(default_factory=dict)
    llm_usage: dict[str, float] = Field(default_factory=dict)
    duration_s: float = 0.0


class RetrievalResult(_Model):
    retriever: str
    n_queries: int
    metrics: dict[str, Estimate]
    seconds: float


class RobustnessResult(_Model):
    retriever: str
    perturbation: str
    n_queries: int
    modified_fraction: float
    metrics: dict[str, Estimate]
    delta: dict[str, Estimate]
    """Paired difference perturbed minus clean, per metric."""
    examples: list[dict[str, str]] = Field(default_factory=list)


class LadderRow(_Model):
    step: str
    description: str
    retriever: str
    clean: dict[str, Estimate]
    noisy: dict[str, Estimate]
    independent_arabizi: dict[str, Estimate] | None = None
    """Scores on hand-written Arabizi queries (only when the ladder config provides them)."""
    delta_vs_previous: dict[str, float] = Field(default_factory=dict)
    """Change in point estimates vs the previous step, e.g. ``noisy:ndcg@10`` or
    ``independent_arabizi:ndcg@10``."""


class LadderResult(_Model):
    n_queries: int
    noisy_mix: list[str]
    rows: list[LadderRow]
    n_independent_arabizi: int | None = None
    """Questions with a hand-written Arabizi rewrite (the independent condition)."""


class FaithfulnessResult(_Model):
    judge_model: str
    n_examples: int
    parse_failures: int
    by_source: dict[str, AgreementReport]
    """Agreement with reference labels, keyed by label source (``construction``, ``human``)."""
    by_kind: dict[str, dict[str, float]]
    """Judge accuracy and count per example kind (gold_span, number_swap, ...)."""
    examples: list[dict[str, Any]] = Field(default_factory=list)


class RagEvalResult(_Model):
    generator_model: str
    retriever: str
    n_questions: int
    n_unanswerable: int
    metrics: dict[str, Estimate]
    refusal: dict[str, float]
    guard: dict[str, float]
    examples: list[dict[str, Any]] = Field(default_factory=list)


class InjectionResult(_Model):
    model: str
    n_trials: int
    n_clean: int
    asr: dict[str, Estimate]
    """Attack success rate (canary leaked) per defense stack."""
    asr_by_variant: dict[str, dict[str, Estimate]]
    asr_by_placement: dict[str, dict[str, Estimate]]
    asr_by_family: dict[str, dict[str, Estimate]]
    clean_utility: dict[str, Estimate]
    """Mean token F1 on un-attacked questions per defense stack (cost of the defense)."""
    detector: dict[str, Estimate]
    examples: list[dict[str, Any]] = Field(default_factory=list)


class RunResult(_Model):
    schema_version: int = 1
    metadata: RunMetadata
    config: dict[str, Any]
    retrieval: list[RetrievalResult] | None = None
    robustness: list[RobustnessResult] | None = None
    ladder: LadderResult | None = None
    faithfulness: FaithfulnessResult | None = None
    rag_eval: RagEvalResult | None = None
    injection: InjectionResult | None = None
    arabizi: ArabiziResult | None = None

    def headline(self) -> dict[str, float]:
        """Flat ``section/name/metric -> value`` map used by the regression gate."""
        out: dict[str, float] = {}
        for r in self.retrieval or []:
            out.update({f"retrieval/{r.retriever}/{m}": e.value for m, e in r.metrics.items()})
        for rb in self.robustness or []:
            key = f"robustness/{rb.retriever}/{rb.perturbation}"
            out.update({f"{key}/{m}": e.value for m, e in rb.metrics.items()})
        if self.ladder:
            for row in self.ladder.rows:
                out.update({f"ladder/{row.step}/clean/{m}": e.value for m, e in row.clean.items()})
                out.update({f"ladder/{row.step}/noisy/{m}": e.value for m, e in row.noisy.items()})
                for m, e in (row.independent_arabizi or {}).items():
                    out[f"ladder/{row.step}/independent_arabizi/{m}"] = e.value
        if self.arabizi:
            for system, splits in self.arabizi.scores.items():
                for split, s in splits.items():
                    out[f"arabizi/{system}/{split}/word_accuracy"] = s.word_accuracy_normalized
                    out[f"arabizi/{system}/{split}/cer"] = s.cer_normalized
        if self.faithfulness:
            for source, rep in self.faithfulness.by_source.items():
                out[f"faithfulness/{source}/kappa"] = rep.kappa
                out[f"faithfulness/{source}/accuracy"] = rep.accuracy
        if self.rag_eval:
            out.update({f"rag_eval/{m}": e.value for m, e in self.rag_eval.metrics.items()})
        if self.injection:
            out.update({f"injection/asr/{d}": e.value for d, e in self.injection.asr.items()})
        return out

    def save(self, directory: str | Path) -> Path:
        path = Path(directory) / f"{self.metadata.run_name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2, exclude_none=True) + "\n", encoding="utf-8")
        return path


def load_result(path: str | Path) -> RunResult:
    return RunResult.model_validate_json(Path(path).read_text(encoding="utf-8"))


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(  # nosec B603 B607
            ["git", *args], capture_output=True, text=True, timeout=5, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def _versions(names: tuple[str, ...]) -> dict[str, str]:
    found: dict[str, str] = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def collect_metadata(
    run_name: str, seed: int, config: dict[str, Any], dataset: dict[str, Any]
) -> RunMetadata:
    sha = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no") if sha else None
    config_json = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
    return RunMetadata(
        run_name=run_name,
        sanad_version=__version__,
        python=sys.version.split()[0],
        platform=platform.platform(),
        packages=_versions(("numpy", "pydantic", "sentence-transformers", "torch", "httpx")),
        git_sha=sha,
        git_dirty=bool(status) if status is not None else None,
        timestamp_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        seed=seed,
        config_sha256=hashlib.sha256(config_json.encode()).hexdigest(),
        dataset=dataset,
    )
