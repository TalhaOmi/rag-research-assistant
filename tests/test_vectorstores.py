import pytest

from paper_assistant.embedders import HashingEmbedder
from paper_assistant.index import build_index, convert_vectors
from paper_assistant.ingest import Chunk
from paper_assistant.retrieve import HybridRetriever
from paper_assistant.vectorstores import open_vector_store

TEXTS = {
    "a": "LIME explains individual predictions with local linear surrogate models",
    "b": "Counterfactual explanations describe the smallest change that flips a decision",
    "c": "Saliency maps highlight pixels that influence the classifier output",
    "d": "Fuzzy controllers for vehicles use interpretable linguistic rules",
}
EMB = HashingEmbedder()


def meta(i):
    return {"paper_id": i, "page": 1}


@pytest.fixture(params=["chroma", "faiss"])
def store(request, tmp_path):
    if request.param == "faiss":
        pytest.importorskip("faiss")
    return open_vector_store(tmp_path, request.param)


def fill(store, keys=TEXTS):
    ids = list(keys)
    store.add(ids, EMB.embed_documents([TEXTS[k] for k in ids]), [meta(i) for i in ids])


def test_nearest_neighbour_is_the_most_similar_text(store):
    fill(store)
    assert store.query(EMB.embed_query("saliency maps for the classifier"), 2)[0] == "c"
    assert store.query(EMB.embed_query("LIME surrogate"), 1) == ["a"]
    assert store.count() == 4


def test_query_never_returns_more_than_exist_and_empty_store_is_fine(store):
    assert store.query(EMB.embed_query("anything"), 5) == []
    fill(store, ["a", "b"])
    assert len(store.query(EMB.embed_query("anything"), 10)) == 2


def test_delete_removes_vectors(store):
    fill(store)
    store.delete(["c", "does-not-exist"])
    assert store.count() == 3
    assert "c" not in store.query(EMB.embed_query("saliency maps pixels"), 10)


def test_adding_an_existing_id_replaces_its_vector(store):
    fill(store, ["a", "b"])
    store.add(["a"], EMB.embed_documents([TEXTS["d"]]), [meta("a")])
    assert store.count() == 2
    assert store.query(EMB.embed_query("fuzzy controllers vehicles"), 1) == ["a"]


def test_export_roundtrips_ids_and_vectors(store):
    fill(store)
    ids, vectors = store.export()
    assert sorted(ids) == sorted(TEXTS)
    expected = dict(zip(TEXTS, EMB.embed_documents(list(TEXTS.values())), strict=True))
    for chunk_id, vector in zip(ids, vectors, strict=True):
        assert vector == pytest.approx(expected[chunk_id], abs=1e-5)


def test_reset_empties_the_store(store):
    fill(store)
    store.reset()
    assert store.count() == 0 and store.query(EMB.embed_query("lime"), 3) == []


def test_data_survives_reopening(store, tmp_path):
    fill(store)
    store.delete(["b"])
    store.persist()
    reopened = open_vector_store(tmp_path, store.name)
    assert reopened.count() == 3
    assert reopened.query(EMB.embed_query("saliency maps"), 1) == ["c"]
    reopened.add(["e"], EMB.embed_documents(["brand new text about trees"]), [meta("e")])
    reopened.persist()
    assert open_vector_store(tmp_path, store.name).count() == 4  # ids never collide after reload


def test_faiss_rejects_vectors_of_a_different_size(tmp_path):
    pytest.importorskip("faiss")
    store = open_vector_store(tmp_path, "faiss")
    store.add(["a"], [[1.0, 0.0, 0.0]], [meta("a")])
    with pytest.raises(ValueError, match="embedder changed"):
        store.add(["b"], [[1.0, 0.0]], [meta("b")])


def test_unknown_store_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="chroma, faiss"):
        open_vector_store(tmp_path, "pinecone")


def test_chroma_and_faiss_agree_on_the_best_chunk(tmp_path):
    """The same vectors in either backend find the same best chunk. Only the top result is
    compared: Chroma's HNSW index is approximate and the tail of a toy corpus is all ties."""
    pytest.importorskip("faiss")
    chunks = [Chunk(f"{k}:p1:c0", k, 1, text) for k, text in TEXTS.items()]
    build_index(chunks, EMB, tmp_path / "idx")
    assert convert_vectors(tmp_path / "idx", "chroma", "faiss") == 4
    for query in ["saliency maps classifier", "local surrogate", "smallest change decision"]:
        results = {
            name: [
                h.chunk.chunk_id
                for h in HybridRetriever.from_index_dir(tmp_path / "idx", EMB, name).search(
                    query, k=4, mode="dense"
                )
            ]
            for name in ("chroma", "faiss")
        }
        assert results["chroma"][0] == results["faiss"][0]
        assert set(results["chroma"]) == set(results["faiss"])


def test_converting_to_the_same_store_is_an_error(tmp_path):
    build_index([Chunk("a:p1:c0", "a", 1, TEXTS["a"])], EMB, tmp_path / "idx")
    with pytest.raises(ValueError, match="same"):
        convert_vectors(tmp_path / "idx", "chroma", "chroma")
