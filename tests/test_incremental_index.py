import pytest

from paper_assistant.embedders import HashingEmbedder
from paper_assistant.index import (
    EmptyStorageError,
    IndexManager,
    IndexMismatchError,
    build_index,
    load_chunks,
    load_documents,
)
from paper_assistant.ingest import Chunk, StoredDoc, plan_sync
from paper_assistant.retrieve import HybridRetriever
from paper_assistant.storage import LocalStorage

from .conftest import make_pdf_bytes, topic_text


class CountingEmbedder(HashingEmbedder):
    """Counts how many texts were embedded: the cost that incremental indexing must avoid."""

    def __init__(self):
        super().__init__()
        self.embedded = 0

    def embed_documents(self, texts):
        self.embedded += len(texts)
        return super().embed_documents(texts)


@pytest.fixture(params=["chroma", "faiss"])
def store_name(request):
    if request.param == "faiss":
        pytest.importorskip("faiss")
    return request.param


@pytest.fixture
def storage(tmp_path):
    s = LocalStorage(tmp_path / "pdfs")
    s.write("alpha", make_pdf_bytes([topic_text("alpha")]))
    s.write("beta", make_pdf_bytes([topic_text("beta"), topic_text("betapage2")]))
    return s


@pytest.fixture
def embedder():
    return CountingEmbedder()


@pytest.fixture
def manager(tmp_path, embedder, store_name):
    return IndexManager(tmp_path / "idx", embedder, vector_store=store_name)


def search(manager, query, k=3):
    retriever = HybridRetriever(manager.chunks(), manager.embedder, manager.store)
    return [h.chunk.paper_id for h in retriever.search(query, k=k)]


# --- sync ---------------------------------------------------------------------------------------


def test_first_sync_indexes_everything_and_stays_consistent(manager, storage):
    report = manager.sync(storage)
    assert sorted(report.added) == ["alpha", "beta"] and not report.updated
    assert manager.verify() == []
    assert manager.store.count() == len(manager.chunks()) == 3  # alpha: 1 page, beta: 2
    registry = load_documents(manager.index_dir)
    fingerprints = {d.doc_id: d.fingerprint for d in storage.list_documents()}
    assert {k: v["fingerprint"] for k, v in registry.items()} == fingerprints
    assert registry["beta"]["n_pages"] == 2 and registry["beta"]["n_chunks"] == 2
    assert search(manager, "alpha3 alpha4", k=1) == ["alpha"]


def test_a_second_sync_embeds_nothing(manager, storage, embedder):
    manager.sync(storage)
    before = embedder.embedded
    report = manager.sync(storage)
    assert sorted(report.unchanged) == ["alpha", "beta"]
    assert not (report.added or report.updated or report.removed)
    assert embedder.embedded == before


def test_changing_one_document_re_embeds_only_that_document(manager, storage, embedder):
    manager.sync(storage)
    alpha_chunk_ids = {c.chunk_id for c in manager.chunks() if c.paper_id == "alpha"}
    before = embedder.embedded
    storage.write("beta", make_pdf_bytes([topic_text("gamma")]))  # new content, one page

    report = manager.sync(storage)

    assert report.updated == ["beta"] and not report.added
    assert embedder.embedded - before == 1  # one new chunk; alpha was not touched
    assert {c.chunk_id for c in manager.chunks() if c.paper_id == "alpha"} == alpha_chunk_ids
    assert manager.verify() == [] and manager.store.count() == 2
    # the old text is gone, the new text is findable
    assert not any("beta5" in c.text or "betapage2" in c.text for c in manager.chunks())
    assert search(manager, "gamma7 gamma8", k=1) == ["beta"]
    assert load_documents(manager.index_dir)["beta"]["n_chunks"] == 1


def test_removing_a_file_removes_its_chunks_and_vectors(manager, storage):
    manager.sync(storage)
    storage.delete("beta")
    report = manager.sync(storage)
    assert report.removed == ["beta"]
    assert {c.paper_id for c in manager.chunks()} == {"alpha"}
    assert manager.store.count() == 1 and manager.verify() == []
    assert "beta" not in search(manager, "beta1 beta2 betapage21", k=5)
    assert list(load_documents(manager.index_dir)) == ["alpha"]


def test_new_file_is_added_without_touching_the_others(manager, storage, embedder):
    manager.sync(storage)
    before = embedder.embedded
    storage.write("delta", make_pdf_bytes([topic_text("delta")]))
    report = manager.sync(storage)
    assert report.added == ["delta"] and embedder.embedded - before == 1
    assert manager.store.count() == 4


def test_an_unreadable_file_is_reported_and_does_not_block_the_rest(manager, storage):
    storage.write("broken", b"%PDF-1.4 this is not really a pdf")
    storage.write("blank", make_pdf_bytes([""]))
    report = manager.sync(storage)
    assert sorted(report.added) == ["alpha", "beta"]
    assert set(report.failed) == {"broken", "blank"}
    assert "no extractable text" in report.failed["blank"]
    assert manager.verify() == []


def test_sync_refuses_to_wipe_the_index_when_storage_looks_empty(manager, storage, tmp_path):
    manager.sync(storage)
    empty = LocalStorage(tmp_path / "wrong-folder")
    with pytest.raises(EmptyStorageError, match="Refusing"):
        manager.sync(empty)
    assert manager.store.count() == 3  # nothing was deleted
    assert manager.sync(empty, allow_empty=True).removed == ["alpha", "beta"]
    assert manager.store.count() == 0 and manager.chunks() == []


def test_progress_callback_reports_each_document(manager, storage):
    messages = []
    manager.sync(storage, progress=messages.append)
    assert messages == ["[1/2] added alpha", "[2/2] added beta"]


# --- single-document operations ---------------------------------------------------------------


def test_upsert_returns_added_then_updated(manager):
    one = [Chunk("d:p1:c0", "d", 1, topic_text("one"))]
    two = [
        Chunk("d:p1:c0", "d", 1, topic_text("two")),
        Chunk("d:p2:c0", "d", 2, topic_text("three")),
    ]
    assert manager.upsert_document("d", one, fingerprint="f1") == "added"
    assert manager.upsert_document("d", two, fingerprint="f2") == "updated"
    assert manager.store.count() == 2 and len(manager.chunks()) == 2
    assert load_documents(manager.index_dir)["d"]["fingerprint"] == "f2"


def test_remove_unknown_document_is_a_no_op(manager, storage):
    manager.sync(storage)
    assert manager.remove_document("nope") is False
    assert manager.remove_document("alpha") is True
    assert manager.store.count() == 2


def test_failed_embedding_leaves_the_old_version_intact(tmp_path, store_name):
    class Flaky(HashingEmbedder):
        fail = False

        def embed_documents(self, texts):
            if self.fail:
                raise RuntimeError("quota exceeded")
            return super().embed_documents(texts)

    embedder = Flaky()
    manager = IndexManager(tmp_path / "idx", embedder, vector_store=store_name)
    manager.upsert_document("d", [Chunk("d:p1:c0", "d", 1, topic_text("old"))], fingerprint="1")
    embedder.fail = True
    with pytest.raises(RuntimeError, match="quota"):
        manager.upsert_document("d", [Chunk("d:p1:c0", "d", 1, topic_text("new"))], fingerprint="2")
    assert manager.verify() == []
    assert manager.chunks()[0].text == topic_text("old")
    assert load_documents(manager.index_dir)["d"]["fingerprint"] == "1"
    assert search(manager, "old3 old4", k=1) == ["d"]


# --- persistence, legacy indexes, safety -----------------------------------------------------------


def test_state_survives_a_restart(tmp_path, storage, embedder, store_name):
    IndexManager(tmp_path / "idx", embedder, vector_store=store_name).sync(storage)
    reopened = IndexManager(tmp_path / "idx", HashingEmbedder(), vector_store=store_name)
    assert reopened.verify() == [] and len(reopened.documents()) == 2
    assert search(reopened, "alpha1 alpha2", k=1) == ["alpha"]
    assert reopened.sync(storage).unchanged  # and a sync after restart still embeds nothing


def test_an_index_built_before_fingerprints_existed_is_adopted_not_re_embedded(
    tmp_path, storage, embedder
):
    """Phase 1 indexes have no documents.json. The first sync must stamp fingerprints on them
    instead of re-embedding the whole corpus (about twelve minutes for 50 real papers)."""
    legacy = [
        Chunk("alpha:p1:c0", "alpha", 1, topic_text("alpha")),
        Chunk("beta:p1:c0", "beta", 1, topic_text("beta")),
        Chunk("beta:p2:c0", "beta", 2, topic_text("betapage2")),
    ]
    build_index(legacy, embedder, tmp_path / "idx", meta={"chunk_tokens": 500})
    (tmp_path / "idx" / "documents.json").unlink()  # exactly what a Phase 1 index looks like
    embedded = embedder.embedded

    manager = IndexManager(tmp_path / "idx", embedder)
    assert {d["doc_id"] for d in manager.documents()} == {"alpha", "beta"}
    report = manager.sync(storage)

    assert sorted(report.adopted) == ["alpha", "beta"] and not report.added
    assert embedder.embedded == embedded  # nothing was embedded
    assert all(d["fingerprint"] for d in manager.documents())
    assert manager.sync(storage).unchanged and not manager.sync(storage).adopted


def test_a_different_embedder_cannot_be_mixed_into_an_existing_index(tmp_path, storage):
    IndexManager(tmp_path / "idx", HashingEmbedder()).sync(storage)

    class Other(HashingEmbedder):
        def __init__(self):
            super().__init__()
            self.name = "other"

    with pytest.raises(IndexMismatchError, match="rebuild"):
        IndexManager(tmp_path / "idx", Other())


def test_existing_chunk_settings_win_over_arguments(tmp_path, storage, embedder):
    IndexManager(tmp_path / "idx", embedder, chunk_tokens=80, overlap_tokens=20).sync(storage)
    again = IndexManager(tmp_path / "idx", embedder, chunk_tokens=999)
    assert (again.chunk_tokens, again.overlap_tokens) == (80, 20)


def test_constructing_a_manager_creates_nothing_on_disk(tmp_path, embedder):
    IndexManager(tmp_path / "idx", embedder)
    assert not (tmp_path / "idx").exists()


def test_files_are_written_atomically(manager, storage):
    manager.sync(storage)
    leftovers = [p.name for p in manager.index_dir.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []
    assert len(load_chunks(manager.index_dir)) == 3


def test_verify_reports_a_vector_chunk_mismatch(manager, storage):
    manager.sync(storage)
    manager.store.delete([manager.chunks()[0].chunk_id])
    assert "vectors" in manager.verify()[0]


# --- the pure planning function ---------------------------------------------------------------


def test_plan_sync_classifies_every_document():
    stored = [
        StoredDoc("same", "f1", 1),
        StoredDoc("edited", "NEW", 1),
        StoredDoc("fresh", "f3", 1),
        StoredDoc("legacy", "f4", 1),
    ]
    registry = {
        "same": {"fingerprint": "f1"},
        "edited": {"fingerprint": "old"},
        "legacy": {"fingerprint": None},
        "gone": {"fingerprint": "f9"},
    }
    plan = plan_sync(stored, registry)
    assert (plan.unchanged, plan.updated, plan.added) == (["same"], ["edited"], ["fresh"])
    assert (plan.adopted, plan.removed) == (["legacy"], ["gone"])
