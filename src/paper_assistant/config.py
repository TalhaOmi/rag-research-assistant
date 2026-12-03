"""Central settings. Anything tunable lives here or in an environment variable.

Values come from the process environment, or from a `.env` file at the project root (never
committed). The environment wins over `.env`.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("PAPER_DATA_DIR", ROOT / "data"))
PDF_DIR = DATA_DIR / "pdfs"
INDEX_DIR = DATA_DIR / "index"
MANIFEST_PATH = DATA_DIR / "papers.csv"
CACHE_DIR = Path(os.getenv("PAPER_CACHE_DIR", ROOT / ".cache"))

# --- Embeddings -------------------------------------------------------------------------------
# bge models want this instruction prefix on *queries* (not on documents).
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BEDROCK_EMBED_MODEL_ID = os.getenv("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")
BEDROCK_EMBED_DIMENSIONS = int(os.getenv("BEDROCK_EMBED_DIMENSIONS", "1024"))

# --- LLM providers ----------------------------------------------------------------------------
# PROVIDER picks the generator: "ollama" (local, free), "anthropic" or "bedrock".
# The default is local so a fresh clone needs no paid account.
PROVIDER = os.getenv("PROVIDER", "ollama")
PROVIDERS = ("ollama", "anthropic", "bedrock")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
# Ollama's default context window is small and silently truncates long prompts. Five ~375-word
# passages plus instructions need roughly 3k tokens, so ask for more.
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))

# GENERATION_MODEL is kept as the Anthropic model name for backwards compatibility.
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", os.getenv("GENERATION_MODEL", "claude-haiku-5-5"))
GENERATION_MODEL = ANTHROPIC_MODEL
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "claude-haiku-5-5")

# Bedrock has no sensible default model: availability depends on the account and region, so
# BEDROCK_MODEL_ID must be set explicitly (the provider fails with a clear message if not).
BEDROCK_REGION = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")

# --- Storage and vector store -----------------------------------------------------------------
STORAGE_BACKEND = os.getenv("STORAGE_BACKEND", "local")  # "local" or "s3"
S3_BUCKET = os.getenv("S3_BUCKET", "")
S3_PREFIX = os.getenv("S3_PREFIX", "papers/")
VECTOR_STORE = os.getenv("VECTOR_STORE", "chroma")  # "chroma" (default) or "faiss"

# --- Document management API -----------------------------------------------------------------
# Upload/delete/sync endpoints are disabled unless ADMIN_TOKEN is set.
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024

# --- Chunking and retrieval -------------------------------------------------------------------
# Chunking is specified in tokens (the unit LLMs and embedders think in) and converted to words.
CHUNK_TOKENS = 500
OVERLAP_TOKENS = 80

TOP_K = 5  # chunks sent to the LLM
CANDIDATES = 20  # how deep each retriever looks before fusion
RRF_K = 60  # reciprocal-rank-fusion constant (60 is the value from the original paper)
