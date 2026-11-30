# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Optional API-key authentication (`SANAD_API_KEYS`, constant-time comparison) and per-client
  token-bucket rate limiting (`SANAD_RATE_LIMIT_PER_MINUTE`) for `POST /query`; both off by
  default.
- `output_guard_mode: block` refuses answers that fail the citation or grounding check
  (`flag`, the default, keeps the previous behaviour).
- `tests/test_manifests.py`: static checks for the restricted Pod Security Standard, the
  OpenShift overlay, resource limits, probes and NetworkPolicy coverage.

### Changed

- Namespace enforces the `restricted` Pod Security Standard (was `baseline`).
- Container images updated to Qdrant v1.20.2, Ollama 0.40.19, vLLM v0.34.0 and uv 0.13.10.
- Request metrics are labelled by route template instead of raw path.

### Fixed

- The CLI no longer crashes with `UnicodeEncodeError` when printing reports to a non-UTF-8
  console (Windows).
- Canary scoring also folds Persian digits.

## [0.1.0] - 2026-11-30

First public release.

### Added

- **Retrieval track:** configurable Arabic normalization (alef variants, yaa/alef maqsura,
  taa marbuta, tashkeel, tatweel, Arabic-Indic digits), BM25, dense retrieval through an
  `Embedder` protocol, hybrid fusion (RRF and weighted), cross-encoder reranking, and
  recall@k, MRR and nDCG@k with bootstrap confidence intervals.
- **Robustness track:** seeded perturbations (Arabizi, diacritics, orthographic variants,
  Arabic-keyboard typos, synthetic Gulf/Egyptian/Levantine lexicon substitution) with paired
  deltas against clean queries.
- **Improvement ladder:** a config-driven ablation that adds one technique per step and
  measures every step on the same clean and noisy query sets.
- **Faithfulness:** a claim-level LLM judge with tolerant JSON parsing, and judge agreement
  (accuracy, Cohen's kappa) against construction labels or human labels.
- **End-to-end RAG evaluation:** context precision/recall, citation precision, refusal
  correctness, faithfulness, answer relevance and token F1.
- **Injection track:** benign canary payloads in MSA, three dialects, Arabizi, code-switched
  text and English, planted at three positions, in a paired design across composable defenses
  (spotlighting, sandwich, heuristic detector).
- **Reference pipeline:** Arabic-aware chunking, query processing, grounded generation with
  citations and refusal, input and output guardrails.
- **Vector stores:** in-memory (default), FAISS and Qdrant adapters; pgvector adapter
  (untested reference).
- **Tooling:** `sanad` CLI (`run`, `report`, `gate`, `ask`, `serve`, `schema`), FastAPI service
  with Prometheus metrics, Docker image, docker compose stack and Kubernetes/OpenShift
  manifests.
- **Results:** ARCD and TyDi QA (Arabic) runs, and a static site with an in-browser playground.
