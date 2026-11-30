"""Download public datasets from the Hugging Face Hub (requires the ``[data]`` extra)."""

from __future__ import annotations

from typing import Any

from sanad.data.loaders import HUB_DATASETS, from_squad_records
from sanad.data.schema import QADataset

__all__ = ["load_hub_dataset"]


def _read_parquet_rows(repo_id: str, filename: str, revision: str) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Public datasets need optional dependencies: pip install 'sanad[data]'"
        ) from exc
    path = hf_hub_download(
        repo_id=repo_id, filename=filename, repo_type="dataset", revision=revision
    )
    rows: list[dict[str, Any]] = pq.read_table(path).to_pylist()
    return rows


def load_hub_dataset(name: str, split: str, corpus_splits: tuple[str, ...]) -> QADataset:
    """Download (or reuse the local Hub cache for) a dataset listed in ``HUB_DATASETS``."""
    info = HUB_DATASETS[name]

    def rows_for(split_name: str) -> list[dict[str, Any]]:
        rows = [
            r
            for f in info.files[split_name]
            for r in _read_parquet_rows(info.repo_id, f, info.revision)
        ]
        if info.id_prefix:
            rows = [r for r in rows if str(r["id"]).startswith(info.id_prefix)]
        return rows

    question_rows = rows_for(split)
    corpus_rows = [r for s in corpus_splits if s != split for r in rows_for(s)]
    return from_squad_records(
        question_rows,
        corpus_records=corpus_rows,
        name=f"{name}:{split}",
        license=info.license,
        source=info.url,
    )
