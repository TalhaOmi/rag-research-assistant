"""Where the source PDFs live. The index does not care whether they are on disk or in S3.

A document id is the file name without `.pdf` (for arXiv papers, the arXiv id). A *fingerprint*
is a string that changes whenever the content changes; the incremental indexer compares
fingerprints to decide what to re-embed. Local storage uses a SHA-256 of the bytes; S3 uses the
object's ETag.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

_DOC_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,127}$")


class StorageError(RuntimeError):
    pass


class DocumentNotFound(StorageError):
    pass


@dataclass(frozen=True)
class StoredDoc:
    doc_id: str
    fingerprint: str
    size: int


def validate_doc_id(doc_id: str) -> str:
    """Reject ids that could escape the storage root or break an S3 key (no slashes, no '..')."""
    if not _DOC_ID.fullmatch(doc_id) or ".." in doc_id:
        raise ValueError(
            f"Invalid document id {doc_id!r}: use letters, digits, '.', '-' and '_' (max 128)."
        )
    return doc_id


def doc_id_from_filename(filename: str) -> str:
    """Make a safe document id from an uploaded file name."""
    stem = re.sub(r"\.pdf$", "", filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1], flags=re.I)
    cleaned = re.sub(r"[^A-Za-z0-9._\-]+", "-", stem).strip("-._")[:128]
    return validate_doc_id(cleaned or "document")


class Storage(Protocol):
    def list_documents(self) -> list[StoredDoc]: ...

    def read(self, doc_id: str) -> bytes: ...

    def write(self, doc_id: str, data: bytes) -> StoredDoc: ...

    def delete(self, doc_id: str) -> bool: ...
