"""The assistant: retrieve, generate, validate, and manage the documents behind it.

One object shared by the API and the CLI. Reads (`ask`) never take the lock; changes
(`add_document`, `delete_document`, `sync`) are serialised, and each one swaps in a freshly
built retriever when it finishes, so a question is always answered against a complete index.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from paper_assistant import config
from paper_assistant.embedders import Embedder, get_embedder
from paper_assistant.generate import Answer, answer_question
from paper_assistant.index import IndexManager, IndexMismatchError, SyncReport, load_meta
from paper_assistant.ingest import ingest_document, load_titles
from paper_assistant.llm import get_provider
from paper_assistant.providers.base import LLMProvider
from paper_assistant.retrieve import HybridRetriever
from paper_assistant.storage import Storage, get_storage, validate_doc_id


class Assistant:
    def __init__(
        self,
        index_dir: Path | None = None,
        *,
        embedder: Embedder | None = None,
        provider: LLMProvider | None = None,
        storage: Storage | None = None,
        vector_store: str | None = None,
    ):
        self.index_dir = Path(index_dir or config.INDEX_DIR)
        self._embedder = embedder
        self._provider = provider
        self._storage = storage
        self.vector_store = vector_store
        self._titles = load_titles()
        self._manager: IndexManager | None = None
        self._retriever: HybridRetriever | None = None
        self._write_lock = threading.RLock()

    # --- lazily built parts ------------------------------------------------------------------
    @property
    def provider(self) -> LLMProvider:
        if self._provider is None:
            self._provider = get_provider()
        return self._provider

    @property
    def storage(self) -> Storage:
        if self._storage is None:
            self._storage = get_storage()
        return self._storage

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = get_embedder(load_meta(self.index_dir).get("embedder", "st"))
        return self._embedder

    @property
    def manager(self) -> IndexManager:
        if self._manager is None:
            self._manager = IndexManager(
                self.index_dir, self.embedder, vector_store=self.vector_store
            )
        return self._manager

    @property
    def titles(self) -> dict[str, str]:
        """paper_id -> title. Uploaded documents have no title, so their id stands in."""
        docs = {d["doc_id"]: d["doc_id"] for d in self.manager.documents()}
        return {**docs, **self._titles}

    @property
    def retriever(self) -> HybridRetriever:
        if self._retriever is None:
            manager = self.manager
            if not manager.exists():
                raise FileNotFoundError(
                    f"No index at {self.index_dir}. Run: python -m paper_assistant build-index"
                )
            problems = manager.verify()
            if problems:
                raise IndexMismatchError("; ".join(problems))
            self._retriever = HybridRetriever(manager.chunks(), self.embedder, manager.store)
        return self._retriever

    def reload(self) -> None:
        """Drop the cached retriever; the next question rebuilds it from the current index."""
        self._retriever = None

    # --- questions ---------------------------------------------------------------------------
    def ask(self, question: str, k: int = config.TOP_K, mode: str = "hybrid") -> Answer:
        retriever = self.retriever  # one reference: unaffected if a reload happens mid-request
        started = time.perf_counter()
        hits = retriever.search(question, k=k, mode=mode)
        retrieval_ms = (time.perf_counter() - started) * 1000
        answer = answer_question(question, hits, self.provider, titles=self.titles)
        answer.retrieval_ms = retrieval_ms
        return answer

    # --- documents ---------------------------------------------------------------------------
    def documents(self) -> list[dict]:
        return [
            {**d, "title": self.titles.get(d["doc_id"], d["doc_id"])}
            for d in self.manager.documents()
        ]

    def add_document(self, doc_id: str, data: bytes) -> dict:
        """Store a PDF and index it (replacing the previous version of the same id).
        Nothing is stored if the PDF cannot be indexed."""
        validate_doc_id(doc_id)
        with self._write_lock:
            manager = self.manager
            parsed = ingest_document(
                doc_id,
                data,
                chunk_tokens=manager.chunk_tokens,
                overlap_tokens=manager.overlap_tokens,
                drop_references=manager.drop_references,
            )  # raises IngestError before anything is written
            stored = self.storage.write(doc_id, data)
            current = manager.registry().get(doc_id)
            if current and current.get("fingerprint") == stored.fingerprint:
                return {"doc_id": doc_id, "status": "unchanged", "n_chunks": current["n_chunks"]}
            status = manager.upsert_document(
                doc_id, parsed.chunks, fingerprint=stored.fingerprint, n_pages=parsed.n_pages
            )
            self.reload()
            return {"doc_id": doc_id, "status": status, "n_chunks": len(parsed.chunks)}

    def delete_document(self, doc_id: str) -> bool:
        """Remove from storage and index. True if it existed in either."""
        validate_doc_id(doc_id)
        with self._write_lock:
            in_storage = self.storage.delete(doc_id)
            in_index = self.manager.remove_document(doc_id)
            self.reload()
            return in_storage or in_index

    def sync(self, *, allow_empty: bool = False, progress=None) -> SyncReport:
        with self._write_lock:
            report = self.manager.sync(self.storage, allow_empty=allow_empty, progress=progress)
            self.reload()
            return report
