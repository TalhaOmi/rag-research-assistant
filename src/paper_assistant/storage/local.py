"""PDFs in a local folder (default: data/pdfs)."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

from paper_assistant.storage.base import DocumentNotFound, StoredDoc, validate_doc_id


class LocalStorage:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, doc_id: str) -> Path:
        path = (self.root / f"{validate_doc_id(doc_id)}.pdf").resolve()
        if path.parent != self.root.resolve():  # belt and braces on top of validate_doc_id
            raise ValueError("document id escapes the storage root")
        return path

    @staticmethod
    def _stored(doc_id: str, data: bytes) -> StoredDoc:
        return StoredDoc(doc_id, hashlib.sha256(data).hexdigest(), len(data))

    def list_documents(self) -> list[StoredDoc]:
        if not self.root.exists():
            return []
        docs = []
        for path in sorted(self.root.glob("*.pdf")):
            try:
                docs.append(self._stored(validate_doc_id(path.stem), path.read_bytes()))
            except ValueError:
                continue  # a file whose name is not a legal id is ignored, not indexed
        return docs

    def read(self, doc_id: str) -> bytes:
        path = self._path(doc_id)
        if not path.exists():
            raise DocumentNotFound(doc_id)
        return path.read_bytes()

    def write(self, doc_id: str, data: bytes) -> StoredDoc:
        path = self._path(doc_id)
        self.root.mkdir(parents=True, exist_ok=True)
        # Write to a temp file then rename: readers never see a half-written PDF.
        fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return self._stored(doc_id, data)

    def delete(self, doc_id: str) -> bool:
        path = self._path(doc_id)
        if not path.exists():
            return False
        path.unlink()
        return True
