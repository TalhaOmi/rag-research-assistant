from __future__ import annotations

from pathlib import Path

from paper_assistant import config
from paper_assistant.storage.base import (
    DocumentNotFound,
    Storage,
    StorageError,
    StoredDoc,
    doc_id_from_filename,
    validate_doc_id,
)
from paper_assistant.storage.local import LocalStorage
from paper_assistant.storage.s3 import S3Storage


def get_storage(backend: str | None = None, *, root: Path | None = None) -> Storage:
    """Storage chosen by STORAGE_BACKEND: "local" (data/pdfs) or "s3"."""
    backend = (backend or config.STORAGE_BACKEND).lower()
    if backend == "local":
        return LocalStorage(root or config.PDF_DIR)
    if backend == "s3":
        return S3Storage(config.S3_BUCKET, config.S3_PREFIX)
    raise StorageError(f"Unknown storage backend {backend!r}; choose 'local' or 's3'")


__all__ = [
    "DocumentNotFound",
    "LocalStorage",
    "S3Storage",
    "Storage",
    "StorageError",
    "StoredDoc",
    "doc_id_from_filename",
    "get_storage",
    "validate_doc_id",
]
