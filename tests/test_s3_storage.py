import boto3
import pytest
from moto import mock_aws

from paper_assistant.storage import S3Storage, StorageError, get_storage
from paper_assistant.storage.base import DocumentNotFound

BUCKET = "paper-test-bucket"


@pytest.fixture
def s3():
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield client


@pytest.fixture
def storage(s3):
    return S3Storage(BUCKET, "papers/", client=s3)


def test_write_read_list_delete_roundtrip(storage):
    stored = storage.write("2304.01543v1", b"%PDF-one")
    assert storage.read("2304.01543v1") == b"%PDF-one"
    listed = storage.list_documents()
    assert [(d.doc_id, d.size) for d in listed] == [("2304.01543v1", 8)]
    assert listed[0].fingerprint == stored.fingerprint
    assert storage.delete("2304.01543v1") is True
    assert storage.delete("2304.01543v1") is False
    assert storage.list_documents() == []


def test_objects_are_stored_under_the_prefix_as_encrypted_pdfs(storage, s3):
    storage.write("doc", b"%PDF-1")
    head = s3.head_object(Bucket=BUCKET, Key="papers/doc.pdf")
    assert head["ContentType"] == "application/pdf"
    assert head["ServerSideEncryption"] == "AES256"


def test_fingerprint_is_stable_for_same_content_and_changes_with_content(storage):
    first = storage.write("doc", b"%PDF-1")
    again = storage.write("doc", b"%PDF-1")
    changed = storage.write("doc", b"%PDF-22")
    assert first.fingerprint == again.fingerprint != changed.fingerprint
    assert storage.list_documents()[0].fingerprint == changed.fingerprint


def test_listing_sees_only_pdfs_directly_under_the_prefix(storage, s3):
    storage.write("keep", b"%PDF-1")
    s3.put_object(Bucket=BUCKET, Key="papers/notes.txt", Body=b"x")
    s3.put_object(Bucket=BUCKET, Key="papers/nested/deep.pdf", Body=b"x")
    s3.put_object(Bucket=BUCKET, Key="other/outside.pdf", Body=b"x")
    s3.put_object(Bucket=BUCKET, Key="papers/bad name.pdf", Body=b"x")
    assert [d.doc_id for d in storage.list_documents()] == ["keep"]


def test_listing_pages_through_more_than_one_response(storage, s3):
    for i in range(1005):  # S3 returns at most 1000 keys per request
        s3.put_object(Bucket=BUCKET, Key=f"papers/doc{i:04d}.pdf", Body=b"%PDF-1")
    assert len(storage.list_documents()) == 1005


def test_reading_a_missing_object_raises_document_not_found(storage):
    with pytest.raises(DocumentNotFound):
        storage.read("absent")


def test_prefixes_isolate_tenants(s3):
    a, b = S3Storage(BUCKET, "team-a/", client=s3), S3Storage(BUCKET, "team-b", client=s3)
    a.write("doc", b"%PDF-a")
    assert b.list_documents() == []
    b.write("doc", b"%PDF-b")  # a prefix without a trailing slash is normalised
    assert a.read("doc") == b"%PDF-a" and b.read("doc") == b"%PDF-b"


@pytest.mark.parametrize("bad", ["../x", "a/b", "", "a b"])
def test_unsafe_ids_never_reach_s3(storage, s3, bad):
    with pytest.raises(ValueError):
        storage.write(bad, b"x")
    assert "Contents" not in s3.list_objects_v2(Bucket=BUCKET)


def test_missing_bucket_is_a_storage_error(s3):
    with pytest.raises(StorageError, match="Cannot list"):
        S3Storage("no-such-bucket", "papers/", client=s3).list_documents()


def test_bucket_name_is_required():
    with pytest.raises(StorageError, match="S3_BUCKET"):
        S3Storage("")


def test_factory_builds_s3_from_settings(monkeypatch, s3):
    monkeypatch.setattr("paper_assistant.config.S3_BUCKET", BUCKET)
    monkeypatch.setattr("paper_assistant.config.S3_PREFIX", "x/")
    assert isinstance(get_storage("s3"), S3Storage)
    with pytest.raises(StorageError, match="Unknown"):
        get_storage("gcs")
