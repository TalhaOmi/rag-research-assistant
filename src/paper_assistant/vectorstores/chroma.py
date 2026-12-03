"""Chroma backend (the default). Stored in <index_dir>/chroma, cosine distance."""

from __future__ import annotations

from pathlib import Path

import chromadb

COLLECTION = "chunks"


class ChromaStore:
    name = "chroma"

    def __init__(self, index_dir: Path):
        self.client = chromadb.PersistentClient(path=str(Path(index_dir) / "chroma"))
        self.collection = self.client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    def add(self, ids: list[str], vectors: list[list[float]], metadatas: list[dict]) -> None:
        if ids:
            # upsert: re-adding an id replaces its vector instead of raising
            self.collection.upsert(ids=ids, embeddings=vectors, metadatas=metadatas)

    def delete(self, ids: list[str]) -> None:
        if ids:
            self.collection.delete(ids=ids)

    def query(self, vector: list[float], n: int) -> list[str]:
        n = min(n, self.collection.count())
        if n == 0:
            return []
        result = self.collection.query(query_embeddings=[vector], n_results=n)
        return list(result["ids"][0])

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        self.client.delete_collection(COLLECTION)
        self.collection = self.client.create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    def export(self) -> tuple[list[str], list[list[float]]]:
        data = self.collection.get(include=["embeddings"])
        return list(data["ids"]), [list(map(float, v)) for v in data["embeddings"]]

    def persist(self) -> None:
        pass  # Chroma writes through
