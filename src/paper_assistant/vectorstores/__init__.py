from __future__ import annotations

from pathlib import Path

from paper_assistant import config
from paper_assistant.vectorstores.base import VectorStore

STORES = ("chroma", "faiss")


def open_vector_store(index_dir: Path, name: str | None = None) -> VectorStore:
    """Open (creating if needed) the vector store `name` inside `index_dir`."""
    name = (name or config.VECTOR_STORE).lower()
    if name == "chroma":
        from paper_assistant.vectorstores.chroma import ChromaStore

        return ChromaStore(index_dir)
    if name == "faiss":
        from paper_assistant.vectorstores.faiss_store import FaissStore

        return FaissStore(index_dir)
    raise ValueError(f"Unknown vector store {name!r}; choose one of: {', '.join(STORES)}")


__all__ = ["STORES", "VectorStore", "open_vector_store"]
