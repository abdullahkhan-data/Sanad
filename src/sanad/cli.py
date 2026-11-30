"""Command-line interface (``sanad --help``)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Annotated

import typer
import yaml
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from sanad import __version__

app = typer.Typer(
    name="sanad",
    help="Sanad: an Arabic RAG trust benchmark and reference pipeline.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

ResultsDir = Annotated[Path, typer.Argument(help="Directory of result JSON files.")]


def _utf8_stdio() -> None:
    """Make stdout/stderr UTF-8 so Arabic text and symbols such as Δ can be printed.

    Windows consoles and redirected output default to a legacy code page (e.g. cp1252), where
    printing a report raised UnicodeEncodeError after the result file had been written.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        reconfigure = getattr(stream, "reconfigure", None)
        if encoding != "utf8" and callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=Console(stderr=True), show_path=False)],
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


@app.callback(invoke_without_command=True)
def _main(
    version: Annotated[bool, typer.Option("--version", help="Show the version and exit.")] = False,
) -> None:
    _utf8_stdio()
    if version:
        console.print(f"sanad {__version__}")
        raise typer.Exit


@app.command()
def run(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Run config YAML.")],
    output_dir: Annotated[Path, typer.Option(help="Where to write the result JSON.")] = Path(
        "results"
    ),
    only: Annotated[list[str] | None, typer.Option(help="Run only these tracks.")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Run every track configured in CONFIG and save results/<name>.json."""
    from sanad.config import load_config
    from sanad.report import render_markdown
    from sanad.runner import run as run_config

    _setup_logging(verbose)
    result = run_config(load_config(config), only=only)
    path = result.save(output_dir)
    sys.stdout.write(render_markdown([result]))
    console.print(f"[green]wrote {path}[/green]")


@app.command()
def report(
    results_dir: ResultsDir = Path("results"),
    markdown: Annotated[Path | None, typer.Option(help="Also write Markdown here.")] = None,
    site_dir: Annotated[
        Path | None, typer.Option(help="Export results and shared data for the static site.")
    ] = None,
) -> None:
    """Summarize result files as Markdown tables (and optionally export them to the site)."""
    from sanad.report import export_site_data, load_results, render_markdown

    text = render_markdown(load_results(results_dir))
    sys.stdout.write(text)
    if markdown is not None:
        markdown.write_text(text, encoding="utf-8")
    if site_dir is not None:
        written = export_site_data(results_dir, site_dir)
        console.print(f"[green]exported {len(written)} files to {site_dir}[/green]")


@app.command()
def gate(
    baseline: Annotated[Path, typer.Option(exists=True, help="Baseline result JSON.")],
    current: Annotated[Path, typer.Option(exists=True, help="Result JSON to check.")],
    tolerance: Annotated[float, typer.Option(help="Allowed absolute drop per metric.")] = 0.02,
    prefix: Annotated[list[str] | None, typer.Option(help="Metric prefix filter.")] = None,
) -> None:
    """Exit with status 1 if any headline metric regressed by more than TOLERANCE."""
    from sanad.gate import compare
    from sanad.results import load_result

    findings = compare(
        load_result(baseline),
        load_result(current),
        tolerance=tolerance,
        prefixes=tuple(prefix or ()),
    )
    table = Table("metric", "baseline", "current", "change", "status")
    for f in findings:
        status = "[red]REGRESSED[/red]" if f.regressed else "[green]ok[/green]"
        current_s = "missing" if f.current is None else f"{f.current:.4f}"
        change = "" if f.change is None else f"{f.change:+.4f}"
        table.add_row(f.metric, f"{f.baseline:.4f}", current_s, change, status)
    console.print(table)
    failed = [f for f in findings if f.regressed]
    if failed:
        console.print(f"[red]{len(failed)} metric(s) regressed beyond {tolerance}[/red]")
        raise typer.Exit(code=1)
    console.print(f"[green]{len(findings)} metric(s) within tolerance {tolerance}[/green]")


@app.command()
def ask(
    question: str,
    config: Annotated[Path, typer.Option(exists=True, help="Pipeline config YAML.")] = Path(
        "configs/pipeline.yaml"
    ),
    dataset: Annotated[str, typer.Option(help="Corpus to index.")] = "fixture:mini_ar",
    no_llm: Annotated[bool, typer.Option("--no-llm", help="Retrieve only.")] = False,
) -> None:
    """Answer QUESTION with the reference pipeline over a corpus (prints JSON)."""
    from sanad.data.loaders import DatasetConfig, load_dataset
    from sanad.llm.client import OpenAICompatibleClient
    from sanad.pipeline.rag import PipelineConfig, build_pipeline

    pipeline_config = PipelineConfig.model_validate(yaml.safe_load(config.read_text("utf-8")))
    client = None if no_llm else OpenAICompatibleClient.from_config(pipeline_config.llm)
    pipeline = build_pipeline(pipeline_config, client)
    pipeline.index(load_dataset(DatasetConfig(name=dataset)).passages, pipeline_config.chunker)
    sys.stdout.write(json.dumps(pipeline.answer(question).to_dict(), ensure_ascii=False, indent=2))
    sys.stdout.write("\n")


@app.command()
def serve(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
) -> None:
    """Start the HTTP API (needs the [serve] extra). Configure with SANAD_* env variables."""
    import uvicorn

    uvicorn.run("sanad.service.app:create_app", factory=True, host=host, port=port)


@app.command()
def schema(
    output_dir: Annotated[Path, typer.Argument()] = Path("schemas"),
) -> None:
    """Write JSON Schemas for golden sets, corpora, run configs and results."""
    from pydantic import BaseModel

    from sanad.config import RunConfig
    from sanad.data.schema import Passage, Question
    from sanad.results import RunResult

    output_dir.mkdir(parents=True, exist_ok=True)
    models: dict[str, type[BaseModel]] = {
        "golden-question": Question,
        "corpus-passage": Passage,
        "run-config": RunConfig,
        "run-result": RunResult,
    }
    for name, model in models.items():
        path = output_dir / f"{name}.schema.json"
        path.write_text(json.dumps(model.model_json_schema(), indent=2) + "\n", encoding="utf-8")
        console.print(f"wrote {path}")


@app.command()
def normalize(text: str) -> None:
    """Print TEXT after default Arabic normalization."""
    from sanad.normalize import ArabicNormalizer

    sys.stdout.write(ArabicNormalizer()(text) + "\n")


@app.command()
def perturb(
    text: str,
    kind: Annotated[
        str, typer.Option(help="arabizi|diacritics|orthographic|keyboard_typo|dialect")
    ],
    dialect: Annotated[str, typer.Option(help="gulf | egyptian | levantine")] = "gulf",
    seed: int = 0,
) -> None:
    """Print TEXT after one seeded perturbation."""
    from pydantic import TypeAdapter

    from sanad.robustness.perturb import Perturbation
    from sanad.robustness.perturb import perturb as apply

    spec: dict[str, str] = {"kind": kind}
    if kind == "dialect":
        spec["dialect"] = dialect
    p = TypeAdapter(Perturbation).validate_python(spec)
    sys.stdout.write(apply(text, p, seed=seed, key="cli") + "\n")
