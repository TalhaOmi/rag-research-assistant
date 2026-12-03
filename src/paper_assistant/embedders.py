"""Turn text into vectors. Two implementations behind one small interface.

* SentenceTransformerEmbedder: the real model (BAAI/bge-small-en-v1.5). Use this for results.
* BedrockEmbedder: Amazon Titan embeddings, an optional managed alternative.
* HashingEmbedder: a deterministic, dependency-free stand-in (hashed bag of words). It lets the
  tests and offline smoke runs exercise the dense-retrieval code path without downloading a
  model. Its numbers are NOT comparable to a real embedding model; never report them.
"""

from __future__ import annotations

import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from paper_assistant import config
from paper_assistant.retrieve_text import tokenize


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = config.EMBED_MODEL, query_prefix: str | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "sentence-transformers is not installed. Run: pip install -e '.[embed]'"
            ) from e
        self.name = "st"
        self.model_name = model_name
        self.query_prefix = config.QUERY_PREFIX if query_prefix is None else query_prefix
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode([self.query_prefix + text], normalize_embeddings=True)[0]
        return vector.tolist()


class HashingEmbedder:
    def __init__(self, dim: int = 512):
        self.name = "hashing"
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[index] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class BedrockEmbedder:
    """Amazon Titan text embeddings through Bedrock (optional: needs AWS credentials and boto3).

    Titan embeds one text per request, so documents are sent from a small thread pool. Vectors
    are requested already normalised, which the vector stores rely on. The default model is
    Titan Text Embeddings V2; other model ids may use a different request format.
    """

    def __init__(
        self,
        model_id: str | None = None,
        region: str | None = None,
        client=None,
        dimensions: int | None = None,
        workers: int = 4,
    ):
        self.name = "bedrock"
        self.model_id = model_id or config.BEDROCK_EMBED_MODEL_ID
        self.dimensions = dimensions or config.BEDROCK_EMBED_DIMENSIONS
        self.workers = workers
        if client is None:
            from paper_assistant.providers.bedrock import make_bedrock_client

            client = make_bedrock_client(region)
        self.client = client

    def _embed(self, text: str) -> list[float]:
        body = {"inputText": text, "dimensions": self.dimensions, "normalize": True}
        try:
            response = self.client.invoke_model(
                modelId=self.model_id,
                body=json.dumps(body),
                accept="application/json",
                contentType="application/json",
            )
            return list(json.loads(response["body"].read())["embedding"])
        except Exception as error:  # noqa: BLE001 - botocore raises several error types
            raise RuntimeError(f"Bedrock embedding failed: {error}") from error

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(self._embed, texts))

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


EMBEDDERS = ("st", "hashing", "bedrock")


def get_embedder(name: str) -> Embedder:
    if name == "st":
        return SentenceTransformerEmbedder()
    if name == "hashing":
        return HashingEmbedder()
    if name == "bedrock":
        return BedrockEmbedder()
    raise ValueError(f"Unknown embedder {name!r}; choose one of: {', '.join(EMBEDDERS)}")
