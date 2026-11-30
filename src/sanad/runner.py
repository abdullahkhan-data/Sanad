"""Execute a :class:`~sanad.config.RunConfig` and produce a :class:`~sanad.results.RunResult`."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict

from sanad.config import RunConfig
from sanad.data.loaders import load_dataset
from sanad.llm.client import ChatClient, OpenAICompatibleClient
from sanad.results import RunResult, collect_metadata
from sanad.tracks.arabizi import run_arabizi
from sanad.tracks.faithfulness import run_faithfulness
from sanad.tracks.injection import run_injection
from sanad.tracks.ladder import run_ladder
from sanad.tracks.rag_eval import run_rag_eval
from sanad.tracks.retrieval import run_retrieval, run_robustness

__all__ = ["ClientFactory", "run"]

log = logging.getLogger(__name__)
ClientFactory = Callable[[RunConfig], ChatClient]


def _default_client(config: RunConfig) -> ChatClient:
    return OpenAICompatibleClient.from_config(config.llm, seed=config.seed)


def run(
    config: RunConfig,
    *,
    only: Iterable[str] | None = None,
    client_factory: ClientFactory = _default_client,
) -> RunResult:
    """Run the configured tracks (optionally a subset) and return the full result."""
    started = time.perf_counter()
    selected = set(only) if only else set(config.tracks())
    unknown = selected - set(config.tracks())
    if unknown:
        raise ValueError(f"tracks not configured in {config.name!r}: {sorted(unknown)}")
    seed, resamples = config.seed, config.bootstrap_resamples
    dataset = load_dataset(config.dataset, seed=seed)
    log.info(
        "dataset %s: %d passages, %d questions",
        dataset.name,
        len(dataset.passages),
        len(dataset.questions),
    )
    metadata = collect_metadata(
        config.name,
        seed,
        config.model_dump(mode="json"),
        {
            "name": dataset.name,
            "license": dataset.license,
            "source": dataset.source,
            "n_passages": len(dataset.passages),
            "n_questions": len(dataset.questions),
        },
    )
    result = RunResult(metadata=metadata, config=config.model_dump(mode="json"))
    needs_llm = selected & {"faithfulness", "rag_eval", "injection"}
    client = client_factory(config) if needs_llm else None

    def section(name: str) -> bool:
        if name in selected:
            log.info("running track: %s", name)
            return True
        return False

    if config.retrieval and section("retrieval"):
        result.retrieval = run_retrieval(config.retrieval, dataset, seed=seed, resamples=resamples)
    if config.robustness and section("robustness"):
        result.robustness = run_robustness(
            config.robustness, dataset, seed=seed, resamples=resamples
        )
    if config.ladder and section("ladder"):
        result.ladder = run_ladder(config.ladder, dataset, seed=seed, resamples=resamples)
    if config.arabizi and section("arabizi"):
        result.arabizi = run_arabizi(config.arabizi, dataset)
    if client is not None:
        result.metadata.models["llm"] = client.model
        if config.faithfulness and section("faithfulness"):
            result.faithfulness = run_faithfulness(config.faithfulness, dataset, client, seed=seed)
        if config.rag_eval and section("rag_eval"):
            result.rag_eval = run_rag_eval(
                config.rag_eval, dataset, client, seed=seed, resamples=resamples
            )
        if config.injection and section("injection"):
            result.injection = run_injection(
                config.injection, dataset, client, seed=seed, resamples=resamples
            )
        usage = getattr(client, "usage", None)
        if usage is not None:
            result.metadata.llm_usage = {k: float(v) for k, v in asdict(usage).items()}
    result.metadata.duration_s = round(time.perf_counter() - started, 1)
    return result
