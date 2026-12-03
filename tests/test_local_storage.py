import pytest

from paper_assistant.storage import (
    DocumentNotFound,
    LocalStorage,
    doc_id_from_filename,
    validate_doc_id,
)


def test_write_read_list_delete_roundtrip(tmp_path):
    storage = LocalStorage(tmp_path / "pdfs")
    stored = storage.write("2304.01543v1", b"%PDF-one")
    assert storage.read("2304.01543v1") == b"%PDF-one"
    assert [d.doc_id for d in storage.list_documents()] == ["2304.01543v1"]
    assert storage.list_documents()[0].fingerprint == stored.fingerprint
    assert storage.delete("2304.01543v1") is True
    assert storage.delete("2304.01543v1") is False
    assert storage.list_documents() == []


def test_fingerprint_changes_with_content_only(tmp_path):
    storage = LocalStorage(tmp_path)
    a = storage.write("doc", b"%PDF-1")
    same = storage.write("doc", b"%PDF-1")
    changed = storage.write("doc", b"%PDF-2")
    assert a.fingerprint == same.fingerprint != changed.fingerprint


def test_reading_a_missing_document_raises(tmp_path):
    with pytest.raises(DocumentNotFound):
        LocalStorage(tmp_path).read("nope")


def test_listing_a_missing_folder_is_empty(tmp_path):
    assert LocalStorage(tmp_path / "absent").list_documents() == []


def test_no_temp_files_are_left_behind(tmp_path):
    LocalStorage(tmp_path).write("doc", b"%PDF-1")
    assert [p.name for p in tmp_path.iterdir()] == ["doc.pdf"]


@pytest.mark.parametrize(
    "bad", ["../evil", "a/b", "a\\b", "", ".hidden", "x" * 129, "a b", "..", "a..b"]
)
def test_ids_that_could_escape_the_folder_are_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        validate_doc_id(bad)
    with pytest.raises(ValueError):
        LocalStorage(tmp_path).write(bad, b"x")
    assert list(tmp_path.iterdir()) == []


def test_files_with_illegal_names_are_ignored_when_listing(tmp_path):
    (tmp_path / "good.pdf").write_bytes(b"%PDF-1")
    (tmp_path / "has space.pdf").write_bytes(b"%PDF-1")
    assert [d.doc_id for d in LocalStorage(tmp_path).list_documents()] == ["good"]


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("My Report (final).pdf", "My-Report-final"),
        ("C:\\Users\\me\\paper.PDF", "paper"),
        ("/tmp/../etc/passwd.pdf", "passwd"),
        ("2304.01543v1.pdf", "2304.01543v1"),
        ("日本語.pdf", "document"),
        ("", "document"),
    ],
)
def test_uploaded_file_names_become_safe_ids(filename, expected):
    assert doc_id_from_filename(filename) == expected
