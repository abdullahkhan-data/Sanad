"""Vector stores behind the :class:`VectorStore` protocol."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict

from sanad.vectorstores.base import InMemoryVectorStore, SearchHit, VectorStore

__all__ = [
    "InMemoryVectorStore",
    "SearchHit",
    "VectorStore",
    "VectorStoreConfig",
    "make_vector_store",
]


class VectorStoreConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["memory", "faiss", "qdrant", "pgvector"] = "memory"
    collection: str = "sanad"
    url: str | None = None
    """Qdrant server URL. Unset means embedded in-memory Qdrant."""
    path: str | None = None
    """Qdrant local storage directory (embedded, persistent)."""
    dsn_env: str = "SANAD_PG_DSN"
    """pgvector: name of the environment variable that holds the connection string."""
    api_key_env: str = "SANAD_QDRANT_API_KEY"


def make_vector_store(config: VectorStoreConfig) -> VectorStore:
    """Build a store; secrets (Qdrant key, Postgres DSN) are read from the environment."""
    if config.kind == "memory":
        return InMemoryVectorStore()
    from sanad.vectorstores import adapters

    if config.kind == "faiss":
        return adapters.FaissVectorStore()
    if config.kind == "qdrant":
        return adapters.QdrantVectorStore(
            config.collection,
            url=config.url,
            path=config.path,
            api_key=os.environ.get(config.api_key_env),
        )
    dsn = os.environ.get(config.dsn_env)  # pragma: no cover - pgvector is untested
    if not dsn:  # pragma: no cover
        raise ValueError(f"set {config.dsn_env} to a PostgreSQL connection string")
    return adapters.PgVectorStore(dsn, config.collection)  # pragma: no cover
