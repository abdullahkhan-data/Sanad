"""Text embedders behind one protocol.

* :class:`HashingEmbedder`: deterministic character n-gram feature hashing. No download, no
  model weights, fully reproducible; used in tests and as a "dense-shaped" lexical baseline.
* :class:`SentenceTransformerEmbedder`: any sentence-transformers bi-encoder, e.g.
  ``intfloat/multilingual-e5-small`` or ``BAAI/bge-m3`` (requires the ``[dense]`` extra).

All embedders return L2-normalized float32 matrices, so inner product equals cosine similarity.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from sanad.normalize import ArabicNormalizer

__all__ = [
    "Embedder",
    "EmbedderConfig",
    "HashingEmbedder",
    "SentenceTransformerEmbedder",
    "make_embedder",
]

Matrix = NDArray[np.float32]


@runtime_checkable
class Embedder(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> Matrix: ...

    def embed_queries(self, texts: Sequence[str]) -> Matrix: ...


def l2_normalize(matrix: Matrix) -> Matrix:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class EmbedderConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["sentence-transformers", "hashing"] = "sentence-transformers"
    model_name: str = "intfloat/multilingual-e5-small"
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    batch_size: int = Field(default=32, gt=0)
    device: str = "cpu"
    max_seq_length: int | None = 512
    dim: int = Field(default=512, gt=0)
    """Hashing embedder only: number of buckets."""


class HashingEmbedder:
    """Signed feature hashing of character n-grams (with word-boundary markers).

    Character n-grams make the representation tolerant of clitics, light typos and missing
    diacritics, which is why it is a useful sanity baseline for Arabic.
    """

    def __init__(self, dim: int = 512, ngram_range: tuple[int, int] = (2, 4)) -> None:
        self._dim = dim
        self.ngram_range = ngram_range
        self._normalize = ArabicNormalizer()

    @property
    def name(self) -> str:
        return f"hashing-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _features(self, text: str) -> dict[int, float]:
        features: dict[int, float] = {}
        lo, hi = self.ngram_range
        for word in self._normalize(text).split():
            padded = f"<{word}>"
            for n in range(lo, hi + 1):
                for i in range(len(padded) - n + 1):
                    digest = hashlib.blake2b(padded[i : i + n].encode(), digest_size=8).digest()
                    value = int.from_bytes(digest, "little")
                    bucket = value % self._dim
                    sign = 1.0 if (value >> 63) & 1 else -1.0
                    features[bucket] = features.get(bucket, 0.0) + sign
        return features

    def _embed(self, texts: Sequence[str]) -> Matrix:
        matrix = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for bucket, value in self._features(text).items():
                matrix[row, bucket] = value
        return l2_normalize(matrix)

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        return self._embed(texts)

    def embed_queries(self, texts: Sequence[str]) -> Matrix:
        return self._embed(texts)


class SentenceTransformerEmbedder:  # pragma: no cover - needs the [dense] extra and model weights
    def __init__(self, config: EmbedderConfig) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("Dense embeddings need: pip install 'sanad[dense]'") from exc
        self.config = config
        self._model: Any = SentenceTransformer(config.model_name, device=config.device)
        if config.max_seq_length is not None:
            self._model.max_seq_length = config.max_seq_length

    @property
    def name(self) -> str:
        return self.config.model_name.rsplit("/", 1)[-1]

    @property
    def dim(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    def _encode(self, texts: Sequence[str]) -> Matrix:
        out = self._model.encode(
            list(texts),
            batch_size=self.config.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(out, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        return self._encode([self.config.passage_prefix + t for t in texts])

    def embed_queries(self, texts: Sequence[str]) -> Matrix:
        return self._encode([self.config.query_prefix + t for t in texts])


def make_embedder(config: EmbedderConfig) -> Embedder:
    if config.kind == "hashing":
        return HashingEmbedder(config.dim)
    return SentenceTransformerEmbedder(config)
