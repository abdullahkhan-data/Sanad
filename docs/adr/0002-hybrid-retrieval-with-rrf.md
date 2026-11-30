# ADR 0002: Hybrid retrieval with RRF as the default upgrade path

- Status: Accepted
- Date: 2026-11-30

## Context

The reference pipeline must work out of the box with no model downloads, which points to BM25
with Arabic normalization (`retrieval/bm25.py`, `normalize.py`, `analysis.py`). Lexical retrieval
is fast, transparent and strong on exact entity and number matches, but it misses paraphrases and
is sensitive to dialectal and Arabizi queries. Multilingual dense retrievers (for example
`intfloat/multilingual-e5-small`, the default `EmbedderConfig.model_name`) cover paraphrase but
can miss rare names and exact strings, and need model weights.

Combining the two requires merging rankings whose scores live on different scales: BM25 scores
are unbounded and corpus-dependent, cosine similarities are bounded but not calibrated against
BM25.

## Decision

- BM25 remains the default retriever in `configs/pipeline.yaml` and in `PipelineConfig`.
- The recommended upgrade path is `HybridRetriever` (`retrieval/hybrid.py`) with
  `fusion: rrf`, combining BM25 and a dense retriever. Reciprocal Rank Fusion scores a document
  as `sum_i w_i / (rrf_k + rank_i(d))` with `rrf_k = 60` by default (Cormack, Clarke and
  Buttcher, 2009). Each child retriever returns `candidate_k` (default 50) candidates.
- A `weighted` fusion (min-max normalized scores, weighted sum) is available for experiments.
- Ties are broken by first appearance, so fused rankings are deterministic.
- An optional cross-encoder reranker can wrap any retriever (`RerankerConfig`).

Whether hybrid helps on a given corpus is an empirical question; the retrieval and ladder tracks
measure it. See `results/` and the README for measured numbers rather than this ADR.

## Consequences

- Fusion needs no score calibration and no tuning beyond `rrf_k`, for which 60 is the
  commonly used default.
- RRF discards score magnitudes, so a retriever that is very confident on one document gets no
  extra credit. The weighted mode exists for cases where that matters.
- Hybrid retrieval doubles index-time work and needs the `[dense]` extra (PyTorch and
  sentence-transformers), which enlarges the container image considerably.
- Hybrid retrieval does not fix every noise type; query processors (`pipeline/query.py`) address
  Arabizi and dialect at the query side.

## Alternatives considered

- **Dense only.** Rejected as a default: weaker on exact names and numbers, needs weights, and
  less transparent to debug.
- **Learned fusion or score calibration.** Rejected: needs training data per corpus and adds a
  component that can silently drift.
- **Weighted score fusion as default.** Rejected: sensitive to score distributions; min-max
  normalization over a short candidate list is unstable.
- **Reranker as the only upgrade.** Kept optional: it improves precision of an existing candidate
  list but cannot recover documents the first stage missed, and it adds latency per query.
