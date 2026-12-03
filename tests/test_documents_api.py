import pytest

pytest.importorskip("httpx")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

from paper_assistant import config  # noqa: E402
from paper_assistant.api import app, get_assistant  # noqa: E402
from paper_assistant.embedders import HashingEmbedder  # noqa: E402
from paper_assistant.index import IndexManager  # noqa: E402
from paper_assistant.pipeline import Assistant  # noqa: E402
from paper_assistant.storage import LocalStorage  # noqa: E402

from .conftest import FakeProvider, make_pdf_bytes, topic_text  # noqa: E402

TOKEN = "s3cret-admin-token"
AUTH = {"X-Admin-Token": TOKEN}


def pdf_files(name="paper.pdf", text=None, topic="newtopic"):
    return {"file": (name, make_pdf_bytes([text or topic_text(topic)]), "application/pdf")}


@pytest.fixture
def storage(tmp_path):
    s = LocalStorage(tmp_path / "pdfs")
    s.write("alpha", make_pdf_bytes([topic_text("alpha")]))
    return s


@pytest.fixture
def assistant(tmp_path, storage):
    a = Assistant(
        tmp_path / "idx",
        embedder=HashingEmbedder(),
        provider=FakeProvider(),
        storage=storage,
    )
    a.sync()
    return a


@pytest.fixture
def client(assistant, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", TOKEN)
    app.dependency_overrides[get_assistant] = lambda: assistant
    yield TestClient(app)
    app.dependency_overrides.clear()


# --- who may call what -----------------------------------------------------------------------


def test_listing_is_public(client):
    body = client.get("/documents").json()
    assert [d["doc_id"] for d in body] == ["alpha"]
    assert body[0]["n_chunks"] == 1


def test_management_is_disabled_when_the_server_has_no_admin_token(client, monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN")
    assert client.post("/documents", files=pdf_files(), headers=AUTH).status_code == 403
    assert client.delete("/documents/alpha", headers=AUTH).status_code == 403
    assert client.post("/documents/sync", headers=AUTH).status_code == 403


@pytest.mark.parametrize("headers", [{}, {"X-Admin-Token": "wrong"}, {"X-Admin-Token": ""}])
def test_wrong_or_missing_token_is_rejected_and_changes_nothing(client, assistant, headers):
    assert client.post("/documents", files=pdf_files(), headers=headers).status_code == 401
    assert client.delete("/documents/alpha", headers=headers).status_code == 401
    assert client.post("/documents/sync", headers=headers).status_code == 401
    assert [d["doc_id"] for d in assistant.documents()] == ["alpha"]


# --- upload ------------------------------------------------------------------------------------


def test_upload_stores_indexes_and_makes_the_document_searchable(client, assistant, storage):
    response = client.post("/documents", files=pdf_files("My Report (final).pdf"), headers=AUTH)
    assert response.status_code == 201
    assert response.json() == {"doc_id": "My-Report-final", "status": "added", "n_chunks": 1}
    assert {d.doc_id for d in storage.list_documents()} == {"alpha", "My-Report-final"}
    hits = assistant.retriever.search("newtopic3 newtopic4", k=1)
    assert hits[0].chunk.paper_id == "My-Report-final"
    assert "My-Report-final" in [d["doc_id"] for d in client.get("/documents").json()]


def test_upload_with_an_explicit_id(client):
    response = client.post(
        "/documents", files=pdf_files(), data={"doc_id": "custom-id"}, headers=AUTH
    )
    assert response.json()["doc_id"] == "custom-id"


def test_uploading_identical_content_is_a_no_op(client):
    files = pdf_files()  # generated once: re-generating a PDF changes its bytes (timestamps)
    first = client.post("/documents", files=files, headers=AUTH).json()
    again = client.post("/documents", files=files, headers=AUTH).json()
    assert first["status"] == "added" and again["status"] == "unchanged"


def test_uploading_new_content_under_the_same_id_replaces_it(client, assistant):
    client.post("/documents", files=pdf_files(topic="first"), headers=AUTH)
    response = client.post("/documents", files=pdf_files(topic="second"), headers=AUTH)
    assert response.json()["status"] == "updated"
    texts = " ".join(c.text for c in assistant.manager.chunks())
    assert "second3" in texts and "first3" not in texts


def test_non_pdf_content_is_rejected(client, storage):
    files = {"file": ("evil.pdf", b"MZ\x90\x00 definitely not a pdf", "application/pdf")}
    response = client.post("/documents", files=files, headers=AUTH)
    assert response.status_code == 422 and "PDF" in response.json()["detail"]
    assert {d.doc_id for d in storage.list_documents()} == {"alpha"}


def test_a_pdf_without_text_is_rejected_and_not_stored(client, storage):
    response = client.post("/documents", files=pdf_files("scan.pdf", text=" "), headers=AUTH)
    assert response.status_code == 422 and "no extractable text" in response.json()["detail"]
    assert {d.doc_id for d in storage.list_documents()} == {"alpha"}


def test_a_corrupt_pdf_is_rejected_and_not_stored(client, storage):
    files = {"file": ("bad.pdf", b"%PDF-1.7 garbage garbage", "application/pdf")}
    assert client.post("/documents", files=files, headers=AUTH).status_code == 422
    assert {d.doc_id for d in storage.list_documents()} == {"alpha"}


@pytest.mark.parametrize("bad_id", ["../escape", "a/b", "has space"])
def test_unsafe_ids_are_rejected(client, storage, bad_id):
    response = client.post("/documents", files=pdf_files(), data={"doc_id": bad_id}, headers=AUTH)
    assert response.status_code == 422
    assert {d.doc_id for d in storage.list_documents()} == {"alpha"}


def test_files_over_the_limit_are_rejected(client, monkeypatch, storage):
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 1000)
    response = client.post("/documents", files=pdf_files(), headers=AUTH)  # a few KB
    assert response.status_code == 413
    assert {d.doc_id for d in storage.list_documents()} == {"alpha"}


def test_a_declared_huge_body_is_refused_before_it_is_read(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 1000)
    big = {"file": ("big.pdf", b"%PDF-" + b"x" * (3 * 1024 * 1024), "application/pdf")}
    assert client.post("/documents", files=big, headers=AUTH).status_code == 413


# --- delete and sync -----------------------------------------------------------------------------


def test_delete_removes_the_document_from_storage_and_index(client, assistant, storage):
    client.post("/documents", files=pdf_files(), data={"doc_id": "extra"}, headers=AUTH)
    response = client.delete("/documents/extra", headers=AUTH)
    assert response.status_code == 200 and response.json() == {"doc_id": "extra", "deleted": True}
    assert {d.doc_id for d in storage.list_documents()} == {"alpha"}
    assert "extra" not in {c.paper_id for c in assistant.manager.chunks()}
    assert assistant.manager.verify() == []
    assert [d["doc_id"] for d in client.get("/documents").json()] == ["alpha"]


def test_deleting_an_unknown_document_is_404(client):
    assert client.delete("/documents/nope", headers=AUTH).status_code == 404


def test_deleting_with_an_unsafe_id_is_422(client):
    assert client.delete("/documents/bad id", headers=AUTH).status_code == 422


def test_sync_picks_up_files_added_directly_to_storage(client, storage):
    storage.write("dropped-in", make_pdf_bytes([topic_text("dropped")]))
    body = client.post("/documents/sync", headers=AUTH).json()
    assert body["added"] == ["dropped-in"] and body["unchanged"] == 1
    assert "dropped-in" in [d["doc_id"] for d in client.get("/documents").json()]


def test_sync_reports_files_it_could_not_index(client, storage):
    storage.write("broken", b"%PDF-1.4 nope")
    body = client.post("/documents/sync", headers=AUTH).json()
    assert "broken" in body["failed"]


def test_sync_refuses_to_delete_everything_unless_told_to(client, assistant, storage):
    storage.delete("alpha")
    response = client.post("/documents/sync", headers=AUTH)
    assert response.status_code == 409 and "Refusing" in response.json()["detail"]
    assert [d["doc_id"] for d in client.get("/documents").json()] == ["alpha"]
    forced = client.post("/documents/sync?allow_empty=true", headers=AUTH)
    assert forced.status_code == 200 and forced.json()["removed"] == ["alpha"]


def test_uploading_into_an_empty_deployment_creates_the_index(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", TOKEN)
    fresh = Assistant(
        tmp_path / "idx",
        embedder=HashingEmbedder(),
        provider=FakeProvider(),
        storage=LocalStorage(tmp_path / "pdfs"),
    )
    app.dependency_overrides[get_assistant] = lambda: fresh
    try:
        client = TestClient(app)
        assert client.post("/ask", json={"question": "anything"}).status_code == 503
        assert client.post("/documents", files=pdf_files(), headers=AUTH).status_code == 201
        assert fresh.retriever.search("newtopic1 newtopic2", k=1)
        assert isinstance(fresh.manager, IndexManager) and fresh.manager.verify() == []
    finally:
        app.dependency_overrides.clear()
