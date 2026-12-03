from pathlib import Path

import httpx
import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

UI = Path(__file__).resolve().parents[1] / "src" / "paper_assistant" / "ui.py"

ANSWER = {
    "answer": "LIME fits a surrogate [2001.00001v1, p.3].",
    "answerable": True,
    "citations": [
        {"paper_id": "2001.00001v1", "page": 3, "title": "T", "url": "https://x/y#page=3"},
        {"paper_id": "uploaded-doc", "page": 1, "title": "", "url": ""},
    ],
    "sources": [{"paper_id": "2001.00001v1", "page": 3, "title": "T", "text": "passage"}],
    "latency_ms": 900,
    "retrieval_ms": 40,
    "generation_ms": 850,
    "provider": "ollama",
    "model": "llama3.2:3b",
    "usage": {"input_tokens": 1000, "output_tokens": 50},
    "cost_usd": 0.0,
}
DOCS = [{"doc_id": "2001.00001v1", "title": "T", "n_chunks": 5, "n_pages": 3, "updated_at": None}]


@pytest.fixture
def api(monkeypatch):
    def get(url, **kwargs):
        return httpx.Response(200, json=DOCS, request=httpx.Request("GET", url))

    def post(url, **kwargs):
        return httpx.Response(200, json=ANSWER, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(httpx, "post", post)


def test_asking_shows_the_answer_citations_and_performance_metrics(api):
    app = AppTest.from_file(str(UI), default_timeout=30).run()
    assert not app.exception
    app.text_input[0].set_value("What does LIME do?")
    app.button[[b.label for b in app.button].index("Ask")].click().run()
    assert not app.exception

    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Total"] == "900 ms"
    assert metrics["Retrieval / generation"] == "40 / 850 ms"
    assert metrics["Tokens in / out"] == "1000 / 50"
    assert metrics["Cost"] == "$0 (local)"
    text = [m.value for m in app.markdown]
    assert "- [T (p.3)](https://x/y#page=3)" in text  # arXiv papers link to the page
    assert "- uploaded-doc (p.1)" in text  # uploads have no URL: plain text, no broken link
    assert any("Session performance" in e.label for e in app.expander)


def test_upload_button_needs_the_admin_token(api):
    app = AppTest.from_file(str(UI), default_timeout=30).run()
    assert app.sidebar.caption[0].value == "1 indexed"
    labels = {b.label: b.disabled for b in app.button}
    assert labels["Upload and index"] is True and labels["Sync with storage"] is True
