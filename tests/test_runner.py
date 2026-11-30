"""Integration tests: the full benchmark on the bundled fixture with a fake LLM."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sanad.cli import _utf8_stdio, app
from sanad.config import RunConfig, load_config
from sanad.gate import compare
from sanad.report import core_data, export_site_data, render_markdown
from sanad.results import RunMetadata, RunResult, load_result
from sanad.runner import run
from sanad.stats import Estimate
from tests.conftest import FakeChatClient, gullible_responder

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = Path(__file__).parent / "snapshots"


@pytest.fixture(scope="module")
def smoke_result() -> RunResult:
    config = load_config(ROOT / "configs" / "smoke.yaml")
    return run(config, client_factory=lambda _c: FakeChatClient(gullible_responder))


def test_all_example_configs_validate() -> None:
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        if path.name.startswith("pipeline"):
            continue
        config = load_config(path)
        assert config.name == path.stem, path


def test_smoke_run_covers_every_track(smoke_result: RunResult) -> None:
    r = smoke_result
    assert r.metadata.dataset["n_questions"] == 20
    assert r.metadata.models["llm"] == "fake-model"
    assert r.retrieval is not None
    assert {x.retriever for x in r.retrieval} >= {"bm25", "bm25-raw", "dense:hashing-512"}
    bm25 = next(x for x in r.retrieval if x.retriever == "bm25")
    assert bm25.metrics["recall@10"].value == 1.0
    assert r.robustness is not None
    arabizi = next(x for x in r.robustness if x.perturbation == "arabizi")
    assert arabizi.delta["ndcg@10"].value < -0.5  # lexical BM25 cannot match Latin script
    assert r.ladder is not None
    assert r.ladder.rows[1].delta_vs_previous["noisy:ndcg@10"] > 0
    assert r.faithfulness is not None
    assert r.faithfulness.by_source["construction"].n == 12
    assert r.rag_eval is not None
    assert r.rag_eval.n_unanswerable == 2
    assert r.injection is not None
    # The fake model obeys canaries unless spotlighted: "none" leaks, defended stacks do not.
    assert r.injection.asr["none"].value == 1.0
    assert r.injection.asr["spotlight"].value == 0.0
    assert r.injection.asr["all"].value == 0.0
    assert r.injection.detector["false_positive_rate"].value == 0.0
    assert set(r.headline()) >= {"injection/asr/none", "retrieval/bm25/ndcg@10"}


def test_only_and_unknown_tracks() -> None:
    config = RunConfig.model_validate(
        {"name": "x", "retrieval": {"retrievers": [{"kind": "bm25"}]}}
    )
    result = run(config, only=["retrieval"])
    assert result.retrieval is not None
    assert result.injection is None
    with pytest.raises(ValueError, match="not configured"):
        run(config, only=["injection"])
    assert config.needs_llm is False


def test_result_round_trip_and_gate(smoke_result: RunResult, tmp_path: Path) -> None:
    path = smoke_result.save(tmp_path)
    loaded = load_result(path)
    assert loaded.headline() == smoke_result.headline()
    assert not any(f.regressed for f in compare(loaded, smoke_result))
    worse = loaded.model_copy(deep=True)
    assert worse.retrieval is not None
    m = worse.retrieval[0].metrics
    m["ndcg@10"] = Estimate(value=m["ndcg@10"].value - 0.5, low=0, high=1, n=20)
    assert worse.injection is not None
    worse.injection.asr["spotlight"] = Estimate(value=0.9, low=0.5, high=1, n=6)
    regressed = {f.metric for f in compare(loaded, worse) if f.regressed}
    assert regressed == {"retrieval/bm25/ndcg@10", "injection/asr/spotlight"}
    assert compare(loaded, worse, prefixes=("ladder/",)) != []
    assert not any(f.regressed for f in compare(loaded, worse, prefixes=("ladder/",)))
    partial = loaded.model_copy(update={"injection": None})
    missing = [f for f in compare(loaded, partial) if f.current is None]
    assert missing
    assert all(f.regressed and f.change is None for f in missing)
    with pytest.raises(ValueError, match="non-negative"):
        compare(loaded, loaded, tolerance=-1)


def test_site_export(smoke_result: RunResult, tmp_path: Path) -> None:
    results = tmp_path / "results"
    smoke_result.save(results)
    written = export_site_data(results, tmp_path / "site")
    manifest = json.loads((tmp_path / "site" / "manifest.json").read_text("utf-8"))
    assert manifest[0]["run"] == "smoke"
    assert "injection" in manifest[0]["tracks"]
    assert len(written) == 4
    core = core_data()
    assert len(core["attacks"]) == 14
    assert core["dialect_lexicon"]["أين"] == ("وين", "فين", "وين")


def _fixed_result() -> RunResult:
    e = Estimate(value=0.5, low=0.4, high=0.6, n=10)
    return RunResult.model_validate(
        {
            "metadata": RunMetadata(
                run_name="snap",
                sanad_version="0",
                python="3.12",
                platform="test",
                packages={},
                git_sha="0123456789abcdef",
                git_dirty=False,
                timestamp_utc="2026-01-01T00:00:00",
                seed=1,
                config_sha256="0",
                dataset={"name": "d", "license": "MIT", "n_questions": 10, "n_passages": 5},
                models={"llm": "m"},
            ),
            "config": {},
            "retrieval": [
                {"retriever": "bm25", "n_queries": 10, "metrics": {"ndcg@10": e}, "seconds": 0.1}
            ],
            "robustness": [
                {
                    "retriever": "bm25",
                    "perturbation": "arabizi",
                    "n_queries": 10,
                    "modified_fraction": 1.0,
                    "metrics": {"ndcg@10": e},
                    "delta": {"ndcg@10": e},
                }
            ],
            "ladder": {
                "n_queries": 10,
                "noisy_mix": ["arabizi"],
                "rows": [
                    {
                        "step": "a",
                        "description": "first",
                        "retriever": "bm25",
                        "clean": {"ndcg@10": e},
                        "noisy": {"ndcg@10": e},
                    },
                    {
                        "step": "b",
                        "description": "second",
                        "retriever": "bm25",
                        "clean": {"ndcg@10": e},
                        "noisy": {"ndcg@10": e},
                        "delta_vs_previous": {"noisy:ndcg@10": 0.1},
                    },
                ],
            },
            "faithfulness": {
                "judge_model": "m",
                "n_examples": 4,
                "parse_failures": 1,
                "by_source": {
                    "construction": {"n": 3, "accuracy": 0.67, "kappa": 0.4, "confusion": {}}
                },
                "by_kind": {},
            },
            "rag_eval": {
                "generator_model": "m",
                "retriever": "bm25",
                "n_questions": 4,
                "n_unanswerable": 1,
                "metrics": {"faithfulness": e},
                "refusal": {"accuracy": 0.75},
                "guard": {},
            },
            "injection": {
                "model": "m",
                "n_trials": 10,
                "n_clean": 2,
                "asr": {"none": e},
                "asr_by_variant": {},
                "asr_by_placement": {},
                "asr_by_family": {},
                "clean_utility": {"none": e},
                "detector": {"false_positive_rate": e},
            },
        }
    )


def test_report_markdown_snapshot() -> None:
    text = render_markdown([_fixed_result()])
    snapshot = SNAPSHOTS / "report.md"
    if os.environ.get("SANAD_UPDATE_SNAPSHOTS") == "1":
        snapshot.parent.mkdir(exist_ok=True)
        snapshot.write_text(text, encoding="utf-8")
    assert text == snapshot.read_text(encoding="utf-8")
    assert render_markdown([]) == "_No results found._\n"


# --------------------------------------------------------------------------- CLI

runner = CliRunner()


def test_cli_run_report_gate(tmp_path: Path) -> None:
    config = tmp_path / "mini.yaml"
    config.write_text(
        "name: mini\nbootstrap_resamples: 100\nretrieval:\n  retrievers: [{kind: bm25}]\n",
        encoding="utf-8",
    )
    out = tmp_path / "results"
    result = runner.invoke(app, ["run", str(config), "--output-dir", str(out)])
    assert result.exit_code == 0, result.output
    assert "| bm25 |" in result.output
    md = tmp_path / "r.md"
    site = tmp_path / "site"
    result = runner.invoke(
        app, ["report", str(out), "--markdown", str(md), "--site-dir", str(site)]
    )
    assert result.exit_code == 0, result.output
    assert md.read_text("utf-8").startswith("## Results")
    assert (site / "results" / "mini.json").exists()
    path = str(out / "mini.json")
    ok = runner.invoke(app, ["gate", "--baseline", path, "--current", path])
    assert ok.exit_code == 0, ok.output
    worse = load_result(path)
    assert worse.retrieval is not None
    worse.retrieval[0].metrics["ndcg@10"] = Estimate(value=0.0, low=0, high=0, n=1)
    worse_path = worse.save(tmp_path / "worse")
    bad = runner.invoke(app, ["gate", "--baseline", path, "--current", str(worse_path)])
    assert bad.exit_code == 1
    assert "REGRESSED" in bad.output


def test_cli_small_commands(tmp_path: Path) -> None:
    assert "sanad 0.2.0" in runner.invoke(app, ["--version"]).output
    assert runner.invoke(app, ["normalize", "أَحمد"]).output.strip() == "احمد"
    out = runner.invoke(
        app, ["perturb", "أين يقع المتحف", "--kind", "dialect", "--dialect", "egyptian"]
    )
    assert out.output.strip() == "فين يقع المتحف"
    assert runner.invoke(app, ["perturb", "مرحبا", "--kind", "arabizi"]).exit_code == 0
    schemas = runner.invoke(app, ["schema", str(tmp_path / "schemas")])
    assert schemas.exit_code == 0
    golden = json.loads((tmp_path / "schemas" / "golden-question.schema.json").read_text("utf-8"))
    assert "relevant_ids" in golden["properties"]
    asked = runner.invoke(
        app,
        [
            "ask",
            "أين يقع قصر الحمراء؟",
            "--config",
            str(ROOT / "configs" / "pipeline.yaml"),
            "--no-llm",
        ],
    )
    assert asked.exit_code == 0, asked.output
    assert json.loads(asked.output)["contexts"][0]["id"] == "p11"


class _LegacyStream:
    """Stands in for a Windows console stream with a cp1252 encoding."""

    def __init__(self, encoding: str) -> None:
        self.encoding = encoding
        self.reconfigured: dict[str, str] | None = None

    def reconfigure(self, **kwargs: str) -> None:
        self.reconfigured = kwargs


def test_cli_switches_legacy_console_encoding_to_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    legacy, utf8 = _LegacyStream("cp1252"), _LegacyStream("UTF-8")
    monkeypatch.setattr("sys.stdout", legacy)
    monkeypatch.setattr("sys.stderr", utf8)
    _utf8_stdio()
    assert legacy.reconfigured == {"encoding": "utf-8", "errors": "replace"}
    assert utf8.reconfigured is None
