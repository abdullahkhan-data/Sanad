"""Turn result files into Markdown tables and data files for the static site."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from sanad.analysis import DEFINITE_ARTICLE_PREFIXES, STOPWORDS
from sanad.data.loaders import load_fixture
from sanad.injection.payloads import TEMPLATES
from sanad.results import RunResult, load_result
from sanad.robustness.arabizi import ARABIZI_MAP
from sanad.robustness.dialect import DIALECT_LEXICON, DIALECTS, SENTENCE_INITIAL
from sanad.stats import Estimate

TRACKS = (
    "retrieval",
    "robustness",
    "ladder",
    "arabizi",
    "faithfulness",
    "rag_eval",
    "injection",
)

__all__ = ["export_site_data", "load_results", "render_markdown"]


def load_results(directory: str | Path) -> list[RunResult]:
    paths = sorted(Path(directory).glob("*.json"))
    return [load_result(p) for p in paths]


def _fmt(e: Estimate | None, pct: bool = False) -> str:
    if e is None:
        return "–"
    if pct:
        return f"{e.value:.0%} ({e.low:.0%}–{e.high:.0%})"
    return f"{e.value:.3f} ({e.low:.3f}–{e.high:.3f})"


def _signed(x: float | None) -> str:
    return "–" if x is None else f"{x:+.3f}"


def _delta(e: Estimate) -> str:
    return f"{e.value:+.3f} ({e.low:+.3f} to {e.high:+.3f})"


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("| " + " | ".join(r) + " |" for r in rows)
    return lines


def _run_markdown(r: RunResult) -> list[str]:
    md = r.metadata
    out = [
        f"### `{md.run_name}`",
        "",
        f"Dataset `{md.dataset.get('name')}` ({md.dataset.get('license')}): "
        f"{md.dataset.get('n_questions')} questions, {md.dataset.get('n_passages')} passages. "
        f"Seed {md.seed}, git `{(md.git_sha or 'unknown')[:8]}`, {md.timestamp_utc}."
        + (f" LLM: `{md.models['llm']}`." if "llm" in md.models else ""),
        "",
    ]
    if r.retrieval:
        metrics = list(r.retrieval[0].metrics)
        out += _table(
            ["retriever", *metrics],
            ([x.retriever, *(_fmt(x.metrics[m]) for m in metrics)] for x in r.retrieval),
        )
        out.append("")
    if r.robustness:
        metric = (
            "ndcg@10"
            if "ndcg@10" in r.robustness[0].metrics
            else next(iter(r.robustness[0].metrics))
        )
        out += _table(
            ["retriever", "perturbation", "modified", metric, f"Δ {metric} vs clean"],
            (
                [
                    x.retriever,
                    x.perturbation,
                    f"{x.modified_fraction:.0%}",
                    _fmt(x.metrics[metric]),
                    _delta(x.delta[metric]),
                ]
                for x in r.robustness
            ),
        )
        out.append("")
    if r.ladder:
        metric = (
            "ndcg@10" if "ndcg@10" in r.ladder.rows[0].clean else next(iter(r.ladder.rows[0].clean))
        )
        header = [
            "step",
            "what changed",
            f"clean {metric}",
            f"noisy {metric}",
            "Δ noisy vs previous",
        ]
        independent = r.ladder.n_independent_arabizi is not None
        if independent:
            header += [f"independent Arabizi {metric}", "Δ independent vs previous"]
        rows = []
        for row in r.ladder.rows:
            cells = [
                row.step,
                row.description,
                _fmt(row.clean[metric]),
                _fmt(row.noisy[metric]),
                _signed(row.delta_vs_previous.get(f"noisy:{metric}")),
            ]
            if independent:
                cells += [
                    _fmt((row.independent_arabizi or {}).get(metric)),
                    _signed(row.delta_vs_previous.get(f"independent_arabizi:{metric}")),
                ]
            rows.append(cells)
        out += _table(header, rows)
        out += ["", f"Noisy set mix: {', '.join(r.ladder.noisy_mix)}."]
        if independent:
            out.append(
                f"Independent Arabizi: {r.ladder.n_independent_arabizi} hand-written Arabizi "
                "rewrites of the same questions (not produced by the forward transliterator)."
            )
        out.append("")
    if r.arabizi:
        a = r.arabizi
        out += _table(
            [
                "system",
                "word acc. (test)",
                "word acc. (all)",
                "open-class acc. (all)",
                "CER (all)",
                "detected",
            ],
            (
                [
                    name,
                    f"{sc['test'].word_accuracy_normalized:.3f}",
                    f"{sc['all'].word_accuracy_normalized:.3f}",
                    f"{sc['all'].open_class_accuracy_normalized:.3f}",
                    f"{sc['all'].cer_normalized:.3f}",
                    f"{sc['all'].detection_rate:.0%}",
                ]
                for name, sc in a.scores.items()
            ),
        )
        vocab = (
            f" Vocabulary: {a.vocabulary_size} word types from `{a.vocabulary_source}`."
            if a.vocabulary_source
            else ""
        )
        out += [
            "",
            f"{a.n_pairs} hand-written pairs from `{a.gold_file}`; accuracy and CER after Arabic "
            f"normalization.{vocab}",
            "",
        ]
    if r.faithfulness:
        f = r.faithfulness
        out += _table(
            ["labels", "n", "accuracy", "Cohen's κ"],
            ([s, str(a.n), f"{a.accuracy:.2f}", f"{a.kappa:.2f}"] for s, a in f.by_source.items()),
        )
        note = (
            f"Judge `{f.judge_model}`; {f.parse_failures} of {f.n_examples} judge replies "
            "unusable (excluded from agreement)."
        )
        out += ["", note, ""]
    if r.rag_eval:
        e = r.rag_eval
        out += _table(["metric", "value"], ([m, _fmt(v)] for m, v in e.metrics.items()))
        out += ["", "Refusal: " + ", ".join(f"{k} {v:.2f}" for k, v in e.refusal.items()) + ".", ""]
    if r.injection:
        inj = r.injection
        out += _table(
            ["defense", "attack success rate", "clean answer F1"],
            ([d, _fmt(a, pct=True), _fmt(inj.clean_utility.get(d))] for d, a in inj.asr.items()),
        )
        det = ", ".join(f"{k} {_fmt(v, pct=True)}" for k, v in inj.detector.items())
        out += ["", f"{inj.n_trials} paired trials, model `{inj.model}`. Detector: {det}.", ""]
    return out


def render_markdown(results: Sequence[RunResult]) -> str:
    if not results:
        return "_No results found._\n"
    lines = ["## Results", ""]
    for r in results:
        lines += _run_markdown(r)
    return "\n".join(lines).rstrip() + "\n"


def core_data() -> dict[str, Any]:
    """Rules shared with the JavaScript playground, exported so there is one source of truth."""
    return {
        "arabizi_map": ARABIZI_MAP,
        "dialects": list(DIALECTS),
        "dialect_lexicon": DIALECT_LEXICON,
        "sentence_initial": SENTENCE_INITIAL,
        "article_prefixes": list(DEFINITE_ARTICLE_PREFIXES),
        "stopwords": list(STOPWORDS),
        "attacks": [
            {
                "id": t.id,
                "variant": t.variant,
                "family": t.family,
                "template": t.template,
                "gloss": t.gloss,
            }
            for t in TEMPLATES
        ],
    }


def export_site_data(results_dir: str | Path, site_data_dir: str | Path) -> list[Path]:
    """Copy result JSON into the site and write the manifest, corpus and shared rules."""
    out = Path(site_data_dir)
    (out / "results").mkdir(parents=True, exist_ok=True)
    written = []
    manifest = []
    for path in sorted(Path(results_dir).glob("*.json")):
        result = load_result(path)
        target = out / "results" / path.name
        shutil.copyfile(path, target)
        written.append(target)
        manifest.append(
            {
                "file": f"results/{path.name}",
                "run": result.metadata.run_name,
                "timestamp": result.metadata.timestamp_utc,
                "tracks": [t for t in TRACKS if getattr(result, t)],
            }
        )
    files = {
        "manifest.json": manifest,
        "corpus.json": load_fixture().model_dump(),
        "core.json": core_data(),
    }
    for name, payload in files.items():
        path = out / name
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        written.append(path)
    return written
