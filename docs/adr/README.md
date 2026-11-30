# Architecture Decision Records

Each ADR records one significant design decision: the context, what was decided, what follows
from it, and what else was considered. ADRs are immutable once accepted; a later ADR supersedes
an earlier one instead of editing it.

| ADR | Title | Status |
| --- | --- | --- |
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted |
| [0002](0002-hybrid-retrieval-with-rrf.md) | Hybrid retrieval with RRF as the default upgrade path | Accepted |
| [0003](0003-canary-token-injection-testing.md) | Canary-token injection testing with benign payloads and a paired design | Accepted |
| [0004](0004-openai-compatible-endpoints.md) | OpenAI-compatible endpoint for generator and judge | Accepted |
| [0005](0005-vector-store-abstraction.md) | Vector store abstraction with an in-memory default | Accepted |
| [0006](0006-arabic-aware-chunking.md) | Sentence-aware Arabic chunking with overlap and header awareness | Accepted |
| [0007](0007-on-prem-first-data-residency.md) | On-prem first and data residency | Accepted |
| [0008](0008-deterministic-seeded-evaluation.md) | Deterministic seeded evaluation with bootstrap and Wilson intervals | Accepted |
| [0009](0009-arabizi-vocabulary-disambiguation.md) | Arabizi conversion with candidate spellings and index-vocabulary disambiguation | Accepted |

To add one, copy the structure of an existing ADR, take the next number, and open a pull request.
