"""Vector stores: where chunk embeddings live and how nearest neighbours are found.

Two interchangeable backends implement this protocol. Chroma is the default (a database with
persistence and metadata). FAISS is a separate, optional backend: a pure similarity-search
library (flat inner-product index) with no database. Both assume vectors are L2-normalised,
so inner product equals cosine similarity.
"""

from __future__ import annotations

from typing import Protocol


class VectorStore(Protocol):
    name: str

    def add(self, ids: list[str], vectors: list[list[float]], metadatas: list[dict]) -> None: ...

    def delete(self, ids: list[str]) -> None: ...

    def query(self, vector: list[float], n: int) -> list[str]:
        """Ids of the n nearest vectors, best first."""

    def count(self) -> int: ...

    def reset(self) -> None:
        """Remove everything."""

    def export(self) -> tuple[list[str], list[list[float]]]:
        """All (ids, vectors), used to copy an index into another backend without re-embedding."""

    def persist(self) -> None:
        """Flush to disk (a no-op for stores that write through)."""
