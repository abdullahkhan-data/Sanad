# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-11-30

Better Arabizi → Arabic query conversion, measured without round-trip bias.

### Added

- **Arabizi v0.2** (`sanad.pipeline.arabizi`): the article and proclitics attach as Arabic writes
  them (`el/al/il`, `l-`, `wel`, `bil`, `lil`, `fel`, assimilated `esh-shams`, `is-salam`,
  `et-tayyara`; spaced, hyphenated or joined); full digit and digraph conventions (`2 3 3' 5 6 6'
  7 7' 8 9 9'`, `sh ch kh gh th dh`), long vowels, final `-a/-ah/-eh/-at/-an`, hamza seats,
  doubled consonants and pronoun suffixes; a closed-class lexicon for pronouns, prepositions and
  question words.
- **Vocabulary disambiguation:** candidate spellings are enumerated by cost and chosen with a
  pluggable `Vocabulary` protocol; the pipeline passes a `CorpusVocabulary` of the indexed chunks
  (`use_index_vocabulary`, default on). Deterministic integer scoring; rules-only fallback.
- **Hand-written evaluation data** (`data/`, CC-BY-4.0, with a data card): 188 Arabizi → Arabic
  gold pairs across MSA, Gulf, Egyptian and Levantine, and Arabizi rewrites of the 300 ARCD ladder
  questions, both written without the forward transliterator.
- **`arabizi` track** (`configs/arabizi_gold.yaml`, `results/arabizi_gold.json`): word accuracy,
  open-class word accuracy, CER and detection rate for v0.1, v0.2 rules and v0.2 with the corpus
  vocabulary. Normalized word accuracy 0.230 → 0.632 (rules) → 0.796 (vocabulary); normalized CER
  0.388 → 0.085 → 0.050.
- **Independent Arabizi ladder condition** (`ladder.independent_arabizi`): every step is also
  scored on the hand-written rewrites. `arcd_ladder` keeps the v0.1 normalizer as step 6 and adds
  the v0.2 converter as step 7. On the independent Arabizi queries nDCG@10 goes from 0.139
  (step 5) to 0.490 (v0.1) and 0.833 (v0.2), against 0.847 on clean queries; on the rule-made
  noisy set (an upper bound) from 0.773 to 0.800. Steps 1-6 reproduce the v0.1 run exactly, which
  is kept in `results/archive/`.
- `arabizi_version: "0.1"` on the `arabizi_to_arabic` query processor reproduces earlier results.
- ADR 0009 (Arabizi disambiguation). The JavaScript/Python parity test runs in a headless
  Chromium-based browser (for example Edge) when Node is not installed.
- Optional API-key authentication (`SANAD_API_KEYS`, constant-time comparison) and per-client
  token-bucket rate limiting (`SANAD_RATE_LIMIT_PER_MINUTE`) for `POST /query`; both off by
  default.
- `output_guard_mode: block` refuses answers that fail the citation or grounding check
  (`flag`, the default, keeps the previous behaviour).
- `tests/test_manifests.py`: static checks for the restricted Pod Security Standard, the
  OpenShift overlay, resource limits, probes and NetworkPolicy coverage.

### Changed

- `is_arabizi` also recognises digit-free Arabizi through unmistakable Arabizi words (`el`,
  `wel`, `shu`, `ezzay`, ...), not only digit letters.
- The playground's query conversion uses the v0.2 converter with the vocabulary of its index.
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
