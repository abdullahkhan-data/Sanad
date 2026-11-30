# ADR 0005: Vector store abstraction with an in-memory default

- Status: Accepted
- Date: 2026-11-30

## Context

Dense retrieval needs somewhere to keep vectors. Benchmark runs want exact, reproducible search
with no services to start. Deployments may already run a vector database, and the choice is
usually made by platform teams rather than by the application. Supporting several backends must
not make the benchmark depend on any of them.

## Decision

- Define a `VectorStore` protocol (`vectorstores/base.py`): `add(ids, vectors)`,
  `search(queries, k)`, `__len__` and `name`. Vectors are L2-normalized float32, search ranks by
  inner product (equal to cosine), and ties are broken by insertion order so results are
  deterministic across backends.
- Default: `InMemoryVectorStore`, exact search with one NumPy matrix multiply and no extra
  dependencies.
- Optional adapters in `vectorstores/adapters.py`, each behind an extra and imported lazily:
  - `FaissVectorStore` (`[faiss]`), exact inner-product index.
  - `QdrantVectorStore` (`[qdrant]`): embedded in memory, embedded on disk (`path`), or a server
    (`url`); API key from `SANAD_QDRANT_API_KEY` (configurable via `api_key_env`).
  - `PgVectorStore` (`[pgvector]`): PostgreSQL with the `vector` extension; DSN from
    `SANAD_PG_DSN`. This is a reference implementation and is **not covered by tests or CI**.
- Selection is declarative via `VectorStoreConfig` (`kind: memory | faiss | qdrant | pgvector`).
  Secrets are read from the environment only.

## Consequences

- Benchmarks run with no services; deployments can move vectors into Qdrant without code
  changes.
- FAISS and Qdrant are tested; pgvector should be validated by anyone who adopts it.
- The protocol is intentionally narrow: no metadata filtering, deletion or updates. Multi-tenant
  isolation by filter is therefore not available through this interface (see the threat model).
- The in-memory store is exact and simple but holds all vectors in each process; it suits
  benchmark-sized corpora rather than very large collections.

## Alternatives considered

- **Hard dependency on one vector database.** Rejected: forces a service on benchmark users and
  a choice on platform teams.
- **Use a framework's vector store abstraction.** Rejected: large dependency surface; the
  four-method protocol covers what Sanad needs.
- **Approximate search by default.** Rejected for benchmarking: approximate indexes add recall
  loss that would be attributed to the retriever.
