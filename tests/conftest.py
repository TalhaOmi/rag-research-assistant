from types import SimpleNamespace

import pymupdf
import pytest

from paper_assistant.ingest import Chunk
from paper_assistant.providers.base import Completion, LLMProvider, Usage
from paper_assistant.retrieve import Hit


def make_hit(paper_id: str, page: int, text: str = "some text", rank: int = 1) -> Hit:
    return Hit(Chunk(f"{paper_id}:p{page}:c0", paper_id, page, text), 1.0, rank)


def make_pdf_bytes(page_texts: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def topic_text(topic: str, words: int = 60) -> str:
    """Distinctive text for one fake document: topic0 topic1 ... (no two topics share a word)."""
    return " ".join(f"{topic}{i}" for i in range(words))


class FakeProvider(LLMProvider):
    """A provider that returns a canned payload (or one computed from the prompt) and records
    every call. It replaces a real LLM everywhere except the provider tests themselves."""

    name = "fake"
    model = "fake-1"

    def __init__(self, payload: dict | None = None, *, router=None, usage: Usage | None = None):
        self.payload = payload or {}
        self.router = router
        self.usage = usage or Usage(100, 20)
        self.calls: list[dict] = []

    def complete(self, *, system, user, tool, max_tokens=1024):
        self.calls.append({"system": system, "user": user, "tool": tool["name"]})
        payload = self.router(tool["name"], user) if self.router else self.payload
        return Completion(payload, self.usage, 12.0, self.name, self.model)


class FakeClient:
    """Stands in for anthropic.Anthropic: returns a canned forced-tool-call payload."""

    def __init__(self, payload: dict, usage=None):
        self.payload = payload
        self.usage = usage
        self.calls: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        block = SimpleNamespace(
            type="tool_use", name=kwargs["tools"][0]["name"], input=self.payload
        )
        return SimpleNamespace(content=[block], usage=self.usage)


@pytest.fixture
def hits():
    return [
        make_hit("2304.01543v1", 4, "SHAP values explain model predictions.", 1),
        make_hit("1812.04608v2", 7, "Metrics for explanations include fidelity.", 2),
    ]
