"""FAISS backend (optional: `pip install -e ".[faiss]"`).

An `IndexFlatIP` does exact inner-product search over all vectors, which for normalised
vectors is exact cosine search. It is wrapped in an `IndexIDMap2` so single vectors can be
removed by integer id. FAISS only knows integer ids, so this class keeps the mapping between
our string chunk ids and FAISS's integers in `ids.json` next to the index file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

INDEX_FILE = "index.faiss"
IDS_FILE = "ids.json"


def _import_faiss():
    try:
        import faiss
        import numpy as np
    except ImportError as error:
        raise RuntimeError(
            "FAISS is not installed. Run: pip install -e '.[faiss]'  (or use VECTOR_STORE=chroma)"
        ) from error
    return faiss, np


class FaissStore:
    name = "faiss"

    def __init__(self, index_dir: Path):
        self.faiss, self.np = _import_faiss()
        self.dir = Path(index_dir) / "faiss"
        self.index = None
        self.int_by_id: dict[str, int] = {}
        self.id_by_int: dict[int, str] = {}
        self.next_int = 0
        if (self.dir / INDEX_FILE).exists():
            self.index = self.faiss.read_index(str(self.dir / INDEX_FILE))
            state = json.loads((self.dir / IDS_FILE).read_text(encoding="utf-8"))
            self.int_by_id = {k: int(v) for k, v in state["ids"].items()}
            self.id_by_int = {v: k for k, v in self.int_by_id.items()}
            self.next_int = int(state["next"])

    def _matrix(self, vectors: list[list[float]]):
        return self.np.asarray(vectors, dtype="float32")

    def add(self, ids: list[str], vectors: list[list[float]], metadatas: list[dict]) -> None:
        if not ids:
            return
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors must have the same length")
        self.delete([i for i in ids if i in self.int_by_id])  # replace semantics, like Chroma
        matrix = self._matrix(vectors)
        if self.index is None:
            self.index = self.faiss.IndexIDMap2(self.faiss.IndexFlatIP(matrix.shape[1]))
        elif matrix.shape[1] != self.index.d:
            raise ValueError(
                f"Vector size {matrix.shape[1]} does not match the index ({self.index.d}): "
                "the embedder changed. Rebuild the index."
            )
        ints = list(range(self.next_int, self.next_int + len(ids)))
        self.next_int += len(ids)
        self.index.add_with_ids(matrix, self.np.asarray(ints, dtype="int64"))
        for chunk_id, i in zip(ids, ints, strict=True):
            self.int_by_id[chunk_id] = i
            self.id_by_int[i] = chunk_id

    def delete(self, ids: list[str]) -> None:
        ints = [self.int_by_id.pop(i) for i in ids if i in self.int_by_id]
        if not ints:
            return
        for i in ints:
            self.id_by_int.pop(i, None)
        self.index.remove_ids(self.np.asarray(ints, dtype="int64"))

    def query(self, vector: list[float], n: int) -> list[str]:
        n = min(n, self.count())
        if n == 0:
            return []
        _, found = self.index.search(self._matrix([vector]), n)
        return [self.id_by_int[int(i)] for i in found[0] if int(i) in self.id_by_int]

    def count(self) -> int:
        return len(self.int_by_id)

    def reset(self) -> None:
        self.index, self.int_by_id, self.id_by_int, self.next_int = None, {}, {}, 0
        for name in (INDEX_FILE, IDS_FILE):
            (self.dir / name).unlink(missing_ok=True)

    def export(self) -> tuple[list[str], list[list[float]]]:
        ids, vectors = [], []
        for chunk_id, i in self.int_by_id.items():
            ids.append(chunk_id)
            vectors.append([float(x) for x in self.index.reconstruct(i)])
        return ids, vectors

    def persist(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        if self.index is None:
            return
        # temp file + rename so a crash cannot leave a truncated index
        tmp_index, tmp_ids = self.dir / "index.faiss.tmp", self.dir / "ids.json.tmp"
        self.faiss.write_index(self.index, str(tmp_index))
        tmp_ids.write_text(
            json.dumps({"ids": self.int_by_id, "next": self.next_int}), encoding="utf-8"
        )
        os.replace(tmp_index, self.dir / INDEX_FILE)
        os.replace(tmp_ids, self.dir / IDS_FILE)
