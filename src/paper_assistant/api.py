"""FastAPI service.

    POST /ask                    answer with validated page-level citations (public)
    GET  /documents              list indexed documents (public, read-only)
    POST /documents              upload a PDF and index it            (needs X-Admin-Token)
    DELETE /documents/{doc_id}   remove a document everywhere         (needs X-Admin-Token)
    POST /documents/sync         make the index match storage         (needs X-Admin-Token)

The management endpoints change what every user sees, so they are disabled unless the server
has an ADMIN_TOKEN, and every call must send it in the `X-Admin-Token` header.
"""

from __future__ import annotations

import hmac
import os
import re
import time
from functools import lru_cache

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from paper_assistant import config
from paper_assistant.index import EmptyStorageError, IndexMismatchError
from paper_assistant.pipeline import Assistant
from paper_assistant.pricing import cost_usd
from paper_assistant.providers.base import ProviderConfigError
from paper_assistant.storage import StorageError, doc_id_from_filename, validate_doc_id

app = FastAPI(title="Research Paper Assistant", version="0.2.0")

MULTIPART_OVERHEAD = 1024 * 1024  # allowance for form fields around the file
_ARXIV_ID = re.compile(r"^(?:[a-z\-]+(?:\.[A-Z]{2})?/)?\d{4}\.?\d{4,5}v\d+$")


def source_url(paper_id: str, page: int) -> str:
    """Link to the page on arXiv, for arXiv papers only. Uploaded documents have no public URL."""
    return f"https://arxiv.org/pdf/{paper_id}#page={page}" if _ARXIV_ID.match(paper_id) else ""


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(default=config.TOP_K, ge=1, le=10)


class CitationOut(BaseModel):
    paper_id: str
    page: int
    title: str = ""
    url: str = ""


class SourceOut(BaseModel):
    paper_id: str
    page: int
    title: str = ""
    text: str


class UsageOut(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    citations: list[CitationOut]
    sources: list[SourceOut]
    latency_ms: int  # total, including retrieval
    retrieval_ms: int = 0
    generation_ms: int = 0
    provider: str = ""
    model: str = ""
    usage: UsageOut = UsageOut()
    cost_usd: float | None = None  # None: prices not configured; 0.0 for local models


class DocumentOut(BaseModel):
    doc_id: str
    title: str = ""
    n_chunks: int = 0
    n_pages: int | None = None
    updated_at: str | None = None


class UploadOut(BaseModel):
    doc_id: str
    status: str  # added | updated | unchanged
    n_chunks: int


class SyncOut(BaseModel):
    added: list[str]
    updated: list[str]
    removed: list[str]
    unchanged: int
    adopted: list[str]
    failed: dict[str, str]


@lru_cache(maxsize=1)
def get_assistant() -> Assistant:
    return Assistant()


def require_admin(x_admin_token: str | None = Header(default=None)) -> None:
    token = os.getenv("ADMIN_TOKEN", "")
    if not token:
        raise HTTPException(
            status_code=403,
            detail="Document management is disabled: set ADMIN_TOKEN on the server.",
        )
    # compare_digest runs in constant time, so response time does not leak how much matched
    if not x_admin_token or not hmac.compare_digest(x_admin_token.encode(), token.encode()):
        raise HTTPException(status_code=401, detail="Missing or invalid X-Admin-Token.")


@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    """Refuse oversized uploads before they are read, using the declared Content-Length.
    (A proxy in front of the service should enforce the same limit for chunked requests.)"""
    if request.method == "POST" and request.url.path == "/documents":
        declared = request.headers.get("content-length")
        if (
            declared
            and declared.isdigit()
            and int(declared) > (config.MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD)
        ):
            return JSONResponse(
                {"detail": f"File too large (limit {config.MAX_UPLOAD_BYTES // 2**20} MB)."},
                status_code=413,
            )
    return await call_next(request)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, assistant: Assistant = Depends(get_assistant)) -> AskResponse:
    started = time.perf_counter()
    try:
        result = assistant.ask(request.question, k=request.k)
    except (FileNotFoundError, IndexMismatchError) as error:
        raise HTTPException(status_code=503, detail=f"Index not ready: {error}") from error
    except ProviderConfigError as error:
        raise HTTPException(status_code=503, detail=f"LLM not configured: {error}") from error
    except Exception as error:  # noqa: BLE001 - surface provider/network problems as a clean 502
        raise HTTPException(status_code=502, detail=f"Generation failed: {error}") from error

    titles = assistant.titles
    return AskResponse(
        answer=result.answer,
        answerable=result.answerable,
        citations=[
            CitationOut(
                paper_id=c.paper_id,
                page=c.page,
                title=titles.get(c.paper_id, ""),
                url=source_url(c.paper_id, c.page),
            )
            for c in result.citations
        ],
        sources=[
            SourceOut(
                paper_id=h.chunk.paper_id,
                page=h.chunk.page,
                title=titles.get(h.chunk.paper_id, ""),
                text=h.chunk.text,
            )
            for h in result.hits
        ],
        latency_ms=int((time.perf_counter() - started) * 1000),
        retrieval_ms=int(result.retrieval_ms),
        generation_ms=int(result.latency_ms),
        provider=result.provider,
        model=result.model,
        usage=UsageOut(
            input_tokens=result.usage.input_tokens, output_tokens=result.usage.output_tokens
        ),
        cost_usd=cost_usd(result.provider, result.usage) if result.provider else None,
    )


@app.get("/documents", response_model=list[DocumentOut])
def list_documents(assistant: Assistant = Depends(get_assistant)) -> list[dict]:
    return assistant.documents()


@app.post(
    "/documents",
    response_model=UploadOut,
    status_code=201,
    dependencies=[Depends(require_admin)],
)
def upload_document(
    file: UploadFile = File(...),
    doc_id: str | None = Form(default=None),
    assistant: Assistant = Depends(get_assistant),
) -> dict:
    """Upload a PDF. An existing id is replaced (re-indexed); identical content is a no-op."""
    data = file.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail=f"File too large (limit {config.MAX_UPLOAD_BYTES // 2**20} MB)."
        )
    if not data.startswith(b"%PDF-"):
        raise HTTPException(status_code=422, detail="Only PDF files are accepted.")
    try:
        chosen = validate_doc_id(doc_id) if doc_id else doc_id_from_filename(file.filename or "")
        return assistant.add_document(chosen, data)
    except ValueError as error:  # bad id, or IngestError (a ValueError subclass)
        raise HTTPException(status_code=422, detail=str(error)) from error
    except IndexMismatchError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except StorageError as error:
        raise HTTPException(status_code=502, detail=f"Storage error: {error}") from error


@app.delete("/documents/{doc_id}", dependencies=[Depends(require_admin)])
def delete_document(doc_id: str, assistant: Assistant = Depends(get_assistant)) -> dict:
    try:
        existed = assistant.delete_document(doc_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except StorageError as error:
        raise HTTPException(status_code=502, detail=f"Storage error: {error}") from error
    if not existed:
        raise HTTPException(status_code=404, detail=f"No document '{doc_id}'.")
    return {"doc_id": doc_id, "deleted": True}


@app.post("/documents/sync", response_model=SyncOut, dependencies=[Depends(require_admin)])
def sync_documents(
    allow_empty: bool = False, assistant: Assistant = Depends(get_assistant)
) -> dict:
    """Index new/changed files in storage and drop vanished ones (embeds only what changed)."""
    try:
        return assistant.sync(allow_empty=allow_empty).to_dict()
    except EmptyStorageError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except StorageError as error:
        raise HTTPException(status_code=502, detail=f"Storage error: {error}") from error
