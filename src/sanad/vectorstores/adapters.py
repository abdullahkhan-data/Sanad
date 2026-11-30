"""Optional vector-store backends: FAISS, Qdrant and pgvector.

Each adapter imports its client lazily, so ``sanad`` installs without them. FAISS and Qdrant
(embedded/local mode) are exercised by the test suite when their extras are installed. The
pgvector adapter needs a running PostgreSQL with the ``vector`` extension and is **not covered by
automated tests**; treat it as a reference implementation.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sanad.vectorstores.base import SearchHit, _check

__all__ = ["FaissVectorStore", "PgVectorStore", "QdrantVectorStore"]


class FaissVectorStore:
    """Exact inner-product search with ``faiss.IndexFlatIP`` (``[faiss]`` extra)."""

    def __init__(self) -> None:
        try:
            import faiss
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("FAISS support needs: pip install 'sanad[faiss]'") from exc
        self._faiss: Any = faiss
        self._index: Any = None
        self._ids: list[str] = []

    @property
    def name(self) -> str:
        return "faiss"

    def add(self, ids: Sequence[str], vectors: NDArray[np.float32]) -> None:
        _check(ids, vectors)
        if self._index is None:
            self._index = self._faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self._ids.extend(ids)

    def search(self, queries: NDArray[np.float32], k: int) -> list[list[SearchHit]]:
        if self._index is None:
            return [[] for _ in range(len(queries))]
        scores, idx = self._index.search(np.ascontiguousarray(queries, dtype=np.float32), k)
        return [
            [(self._ids[i], float(s)) for s, i in zip(srow, irow, strict=True) if i >= 0]
            for srow, irow in zip(scores, idx, strict=True)
        ]

    def __len__(self) -> int:
        return len(self._ids)


class QdrantVectorStore:
    """Qdrant collection with cosine distance (``[qdrant]`` extra).

    ``location=":memory:"`` or ``path=...`` runs Qdrant embedded in-process (no server); ``url``
    connects to a server such as the one in ``docker-compose.yml``.
    """

    def __init__(
        self,
        collection: str = "sanad",
        *,
        location: str | None = ":memory:",
        url: str | None = None,
        path: str | None = None,
        api_key: str | None = None,
    ) -> None:
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("Qdrant support needs: pip install 'sanad[qdrant]'") from exc
        self._models: Any = models
        if url or path:
            location = None
        self._client: Any = QdrantClient(location=location, url=url, path=path, api_key=api_key)
        self.collection = collection
        self._count = 0

    @property
    def name(self) -> str:
        return "qdrant"

    def add(self, ids: Sequence[str], vectors: NDArray[np.float32]) -> None:
        _check(ids, vectors)
        models = self._models
        if not self._client.collection_exists(self.collection):
            self._client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(
                    size=int(vectors.shape[1]), distance=models.Distance.COSINE
                ),
            )
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, pid)),
                vector=vec.tolist(),
                payload={"sanad_id": pid, "order": self._count + n},
            )
            for n, (pid, vec) in enumerate(zip(ids, vectors, strict=True))
        ]
        self._client.upsert(self.collection, points=points, wait=True)
        self._count += len(points)

    def search(self, queries: NDArray[np.float32], k: int) -> list[list[SearchHit]]:
        if self._count == 0:
            return [[] for _ in range(len(queries))]
        results: list[list[SearchHit]] = []
        for q in queries:
            response = self._client.query_points(
                self.collection, query=q.tolist(), limit=k, with_payload=True
            )
            hits = sorted(response.points, key=lambda p: (-round(p.score, 6), p.payload["order"]))
            results.append([(p.payload["sanad_id"], float(p.score)) for p in hits])
        return results

    def __len__(self) -> int:
        return self._count


class PgVectorStore:  # pragma: no cover - requires a PostgreSQL server; untested by CI
    """PostgreSQL + pgvector (``[pgvector]`` extra). Reference implementation, untested."""

    def __init__(self, dsn: str, table: str = "sanad_vectors") -> None:
        try:
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError as exc:
            raise ImportError("pgvector support needs: pip install 'sanad[pgvector]'") from exc
        if not table.isidentifier():
            raise ValueError("table name must be a plain identifier")
        self.table = table
        self._conn: Any = psycopg.connect(dsn, autocommit=True)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        self._dim: int | None = None

    @property
    def name(self) -> str:
        return "pgvector"

    def add(self, ids: Sequence[str], vectors: NDArray[np.float32]) -> None:
        _check(ids, vectors)
        if self._dim is None:
            self._dim = int(vectors.shape[1])
            self._conn.execute(
                f"CREATE TABLE IF NOT EXISTS {self.table} "  # nosec B608 - identifier validated
                f"(ord BIGSERIAL, id TEXT PRIMARY KEY, embedding vector({self._dim}))"
            )
        with self._conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.table} (id, embedding) VALUES (%s, %s)",  # nosec B608
                list(zip(ids, vectors, strict=True)),
            )

    def search(self, queries: NDArray[np.float32], k: int) -> list[list[SearchHit]]:
        sql = (
            f"SELECT id, 1 - (embedding <=> %s) AS score FROM {self.table} "  # nosec B608
            "ORDER BY embedding <=> %s, ord LIMIT %s"
        )
        return [
            [(r[0], float(r[1])) for r in self._conn.execute(sql, (q, q, k)).fetchall()]
            for q in queries
        ]

    def __len__(self) -> int:
        row = self._conn.execute(f"SELECT count(*) FROM {self.table}").fetchone()  # nosec B608
        return int(row[0]) if row else 0
