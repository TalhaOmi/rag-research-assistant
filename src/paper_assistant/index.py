"""The index on disk, updatable one document at a time.

Layout of an index directory:

    chunks.jsonl     text + paper + page of every chunk (BM25 and display read this)
    documents.json   registry: doc_id -> fingerprint, chunk count, page count, timestamp
    meta.json        which embedder and chunk settings built it
    chroma/ | faiss/ the vectors (one or both backends; see vectorstores/)

`IndexManager` adds, replaces and removes single documents, and `sync` brings the index in
line with a storage backend while embedding ONLY new or changed documents. Embedding is the
slow step (minutes on a CPU), so this is what makes updates cheap.

Write order is vectors, then chunks.jsonl, then documents.json. Each file is replaced
atomically. If the process dies between steps the counts disagree, which `verify()` reports;
`build-index` rebuilds from storage.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from paper_assistant import config
from paper_assistant.embedders import Embedder
from paper_assistant.ingest import Chunk, IngestError, ingest_document, plan_sync
from paper_assistant.storage.base import Storage
from paper_assistant.vectorstores import VectorStore, open_vector_store

CHUNKS_FILE = "chunks.jsonl"
META_FILE = "meta.json"
DOCS_FILE = "documents.json"
BATCH_SIZE = 64


class IndexMismatchError(RuntimeError):
    """The index and the requested embedder / vector store do not belong together."""


class EmptyStorageError(RuntimeError):
    """Storage is empty but the index is not; refusing to delete everything."""


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save_chunks(chunks: list[Chunk], index_dir: Path) -> None:
    text = "".join(json.dumps(c.to_dict(), ensure_ascii=False) + "\n" for c in chunks)
    _atomic_write(Path(index_dir) / CHUNKS_FILE, text)


def load_chunks(index_dir: Path) -> list[Chunk]:
    path = Path(index_dir) / CHUNKS_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"No index at {index_dir}. Run: python -m paper_assistant build-index"
        )
    with open(path, encoding="utf-8") as f:
        return [Chunk.from_dict(json.loads(line)) for line in f if line.strip()]


def load_meta(index_dir: Path) -> dict:
    path = Path(index_dir) / META_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_documents(index_dir: Path) -> dict[str, dict]:
    path = Path(index_dir) / DOCS_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    adopted: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "added": self.added,
            "updated": self.updated,
            "removed": self.removed,
            "unchanged": len(self.unchanged),
            "adopted": self.adopted,
            "failed": self.failed,
        }


class IndexManager:
    def __init__(
        self,
        index_dir: Path,
        embedder: Embedder,
        *,
        vector_store: str | None = None,
        chunk_tokens: int | None = None,
        overlap_tokens: int | None = None,
        drop_references: bool | None = None,
    ):
        self.index_dir = Path(index_dir)
        self.embedder = embedder
        self.lock = threading.RLock()
        meta = load_meta(self.index_dir)
        if meta.get("embedder") and meta["embedder"] != embedder.name:
            raise IndexMismatchError(
                f"The index was built with embedder '{meta['embedder']}' but '{embedder.name}' "
                "was requested. Vectors from different embedders cannot be mixed: rebuild with "
                "`python -m paper_assistant build-index`."
            )
        # Settings of an existing index win, so every document is chunked the same way.
        self.chunk_tokens = int(meta.get("chunk_tokens", chunk_tokens or config.CHUNK_TOKENS))
        self.overlap_tokens = int(
            meta.get("overlap_tokens", overlap_tokens or config.OVERLAP_TOKENS)
        )
        self.drop_references = bool(meta.get("drop_references", drop_references or False))
        self.extra_meta = {
            k: v
            for k, v in meta.items()
            if k not in {"embedder", "n_chunks", "n_documents", "vector_store"}
        }
        self._store_name = vector_store
        self._store: VectorStore | None = None
        self._chunks: list[Chunk] | None = None
        self._registry: dict[str, dict] | None = None

    # --- state -----------------------------------------------------------------------------
    @property
    def store(self) -> VectorStore:
        """Opened on first use, so merely constructing a manager touches nothing on disk."""
        if self._store is None:
            self._store = open_vector_store(self.index_dir, self._store_name)
        return self._store

    def exists(self) -> bool:
        return (self.index_dir / CHUNKS_FILE).exists()

    def chunks(self) -> list[Chunk]:
        if self._chunks is None:
            self._chunks = load_chunks(self.index_dir)
        return list(self._chunks)

    def registry(self) -> dict[str, dict]:
        """doc_id -> entry. An index built before the registry existed is adopted from its
        chunks, with no fingerprints yet (the next sync stamps them without re-embedding)."""
        if self._registry is None:
            self._registry = load_documents(self.index_dir)
            if not self._registry and self.exists():
                counts: dict[str, int] = {}
                pages: dict[str, int] = {}
                for c in self.chunks():
                    counts[c.paper_id] = counts.get(c.paper_id, 0) + 1
                    pages[c.paper_id] = max(pages.get(c.paper_id, 0), c.page)
                self._registry = {
                    doc: {
                        "fingerprint": None,
                        "n_chunks": n,
                        "n_pages": pages[doc],
                        "updated_at": None,
                    }
                    for doc, n in counts.items()
                }
        return self._registry

    def documents(self) -> list[dict]:
        return [{"doc_id": doc, **entry} for doc, entry in sorted(self.registry().items())]

    def verify(self) -> list[str]:
        """Problems found (empty list = consistent)."""
        problems = []
        if self.exists() and self.store.count() != len(self.chunks()):
            problems.append(
                f"{len(self.chunks())} chunks but {self.store.count()} vectors in "
                f"'{self.store.name}'. Run build-index (or convert-vectors for a new backend)."
            )
        return problems

    def _commit(self, chunks: list[Chunk], registry: dict[str, dict]) -> None:
        chunks = sorted(chunks, key=lambda c: c.paper_id)  # stable: order within a doc is kept
        counts: dict[str, int] = {}
        for c in chunks:
            counts[c.paper_id] = counts.get(c.paper_id, 0) + 1
        for doc, entry in registry.items():
            entry["n_chunks"] = counts.get(doc, 0)
        save_chunks(chunks, self.index_dir)
        _atomic_write(self.index_dir / DOCS_FILE, json.dumps(registry, indent=2))
        _atomic_write(
            self.index_dir / META_FILE,
            json.dumps(
                {
                    **self.extra_meta,
                    "embedder": self.embedder.name,
                    "vector_store": self.store.name,
                    "chunk_tokens": self.chunk_tokens,
                    "overlap_tokens": self.overlap_tokens,
                    "drop_references": self.drop_references,
                    "n_chunks": len(chunks),
                    "n_documents": len(registry),
                },
                indent=2,
            ),
        )
        self._chunks, self._registry = chunks, registry

    def _embed_all(self, chunks: list[Chunk]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            vectors.extend(self.embedder.embed_documents([c.text for c in batch]))
        return vectors

    def _embed_and_add(self, chunks: list[Chunk]) -> None:
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            self.store.add(
                [c.chunk_id for c in batch],
                self.embedder.embed_documents([c.text for c in batch]),
                [{"paper_id": c.paper_id, "page": c.page} for c in batch],
            )

    # --- changes ---------------------------------------------------------------------------
    def reset(self) -> None:
        """Forget everything (chunks, registry, vectors)."""
        with self.lock:
            self.store.reset()
            self.store.persist()
            for name in (CHUNKS_FILE, DOCS_FILE):
                (self.index_dir / name).unlink(missing_ok=True)
            self._chunks, self._registry = [], {}

    def upsert_document(
        self,
        doc_id: str,
        chunks: list[Chunk],
        *,
        fingerprint: str | None,
        n_pages: int | None = None,
    ) -> str:
        """Add the document, or replace its chunks if it is already indexed.
        Returns "added" or "updated"."""
        with self.lock:
            registry = dict(self.registry())
            old = self.chunks() if self.exists() else []
            old_ids = [c.chunk_id for c in old if c.paper_id == doc_id]
            status = "updated" if doc_id in registry else "added"
            # Embed FIRST: if this fails (network, quota, model error) nothing has changed yet.
            vectors = self._embed_all(chunks)
            self.store.delete(old_ids)
            self.store.add(
                [c.chunk_id for c in chunks],
                vectors,
                [{"paper_id": c.paper_id, "page": c.page} for c in chunks],
            )
            self.store.persist()
            registry[doc_id] = {
                "fingerprint": fingerprint,
                "n_chunks": len(chunks),
                "n_pages": n_pages,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            self._commit([c for c in old if c.paper_id != doc_id] + chunks, registry)
            return status

    def remove_document(self, doc_id: str) -> bool:
        with self.lock:
            registry = dict(self.registry())
            if doc_id not in registry:
                return False
            old = self.chunks() if self.exists() else []
            self.store.delete([c.chunk_id for c in old if c.paper_id == doc_id])
            self.store.persist()
            registry.pop(doc_id)
            self._commit([c for c in old if c.paper_id != doc_id], registry)
            return True

    def ingest_bytes(self, doc_id: str, data: bytes, fingerprint: str | None) -> tuple[str, int]:
        """Chunk a PDF with this index's settings and upsert it. Returns (status, n_chunks)."""
        doc = ingest_document(
            doc_id,
            data,
            chunk_tokens=self.chunk_tokens,
            overlap_tokens=self.overlap_tokens,
            drop_references=self.drop_references,
        )
        status = self.upsert_document(
            doc_id, doc.chunks, fingerprint=fingerprint, n_pages=doc.n_pages
        )
        return status, len(doc.chunks)

    def sync(
        self,
        storage: Storage,
        *,
        allow_empty: bool = False,
        progress: Callable[[str], None] | None = None,
    ) -> SyncReport:
        """Make the index match storage, embedding only what is new or changed."""
        say = progress or (lambda _msg: None)
        with self.lock:
            stored = {d.doc_id: d for d in storage.list_documents()}
            plan = plan_sync(stored.values(), self.registry())
            if not stored and self.registry() and not allow_empty:
                raise EmptyStorageError(
                    "Storage lists no documents but the index holds "
                    f"{len(self.registry())}. Refusing to delete them all (wrong bucket, prefix "
                    "or folder?). Re-run with allow_empty / --allow-empty if that is intended."
                )
            report = SyncReport(unchanged=plan.unchanged)

            if plan.adopted:  # stamp fingerprints on a pre-registry index: no embedding needed
                registry = dict(self.registry())
                for doc_id in plan.adopted:
                    registry[doc_id] = {
                        **registry[doc_id],
                        "fingerprint": stored[doc_id].fingerprint,
                    }
                self._commit(self.chunks(), registry)
                report.adopted = plan.adopted

            todo = [(d, "added") for d in plan.added] + [(d, "updated") for d in plan.updated]
            for n, (doc_id, kind) in enumerate(todo, start=1):
                say(f"[{n}/{len(todo)}] {kind} {doc_id}")
                try:
                    self.ingest_bytes(doc_id, storage.read(doc_id), stored[doc_id].fingerprint)
                except (IngestError, OSError) as error:
                    report.failed[doc_id] = str(error)
                    continue
                (report.added if kind == "added" else report.updated).append(doc_id)

            for doc_id in plan.removed:
                say(f"removing {doc_id}")
                self.remove_document(doc_id)
                report.removed.append(doc_id)
            return report


def convert_vectors(index_dir: Path, source: str, target: str, batch_size: int = 1000) -> int:
    """Copy every vector from one backend to another without re-embedding (the embedding is the
    slow, sometimes paid, step). Returns the number of vectors copied."""
    index_dir = Path(index_dir)
    if source == target:
        raise ValueError("source and target are the same vector store")
    src, dst = open_vector_store(index_dir, source), open_vector_store(index_dir, target)
    ids, vectors = src.export()
    by_id = {c.chunk_id: c for c in load_chunks(index_dir)}
    dst.reset()
    for start in range(0, len(ids), batch_size):
        batch_ids = ids[start : start + batch_size]
        dst.add(
            batch_ids,
            vectors[start : start + batch_size],
            [{"paper_id": by_id[i].paper_id, "page": by_id[i].page} for i in batch_ids],
        )
    dst.persist()
    return len(ids)


def build_index(
    chunks: list[Chunk],
    embedder: Embedder,
    index_dir: Path,
    *,
    meta: dict | None = None,
    vector_store: str | None = None,
) -> None:
    """(Re)build an index from ready-made chunks. Used by evals that chunk the PDFs in several
    ways; documents get no fingerprint, so a later `sync` adopts rather than re-embeds them."""
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    meta_path = index_dir / META_FILE
    meta_path.unlink(missing_ok=True)  # a rebuild may legitimately change the embedder
    manager = IndexManager(index_dir, embedder, vector_store=vector_store)
    manager.extra_meta = dict(meta or {})
    manager.chunk_tokens = int((meta or {}).get("chunk_tokens", manager.chunk_tokens))
    manager.overlap_tokens = int((meta or {}).get("overlap_tokens", manager.overlap_tokens))
    manager.drop_references = bool((meta or {}).get("drop_references", False))
    manager.reset()
    manager._embed_and_add(chunks)
    manager.store.persist()
    registry: dict[str, dict] = {}
    for c in chunks:
        entry = registry.setdefault(
            c.paper_id, {"fingerprint": None, "n_chunks": 0, "n_pages": 0, "updated_at": None}
        )
        entry["n_pages"] = max(entry["n_pages"], c.page)
    manager._commit(chunks, registry)
