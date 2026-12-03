"""PDFs in an S3 bucket under a key prefix. Credentials come from the normal AWS chain
(environment, shared config, or an IAM role); nothing is stored in this project."""

from __future__ import annotations

from paper_assistant import config
from paper_assistant.storage.base import (
    DocumentNotFound,
    StorageError,
    StoredDoc,
    validate_doc_id,
)


class S3Storage:
    def __init__(self, bucket: str, prefix: str = "papers/", client=None):
        if not bucket:
            raise StorageError("S3_BUCKET is not set.")
        self.bucket = bucket
        self.prefix = prefix if not prefix or prefix.endswith("/") else prefix + "/"
        self._client = client

    @property
    def client(self):
        if self._client is None:
            try:
                import boto3
            except ImportError as error:
                raise StorageError(
                    "boto3 is not installed. Run: pip install -e '.[bedrock]'"
                ) from error
            self._client = boto3.client("s3", region_name=config.BEDROCK_REGION)
        return self._client

    def _key(self, doc_id: str) -> str:
        return f"{self.prefix}{validate_doc_id(doc_id)}.pdf"

    def list_documents(self) -> list[StoredDoc]:
        docs = []
        paginator = self.client.get_paginator("list_objects_v2")
        try:
            for page in paginator.paginate(Bucket=self.bucket, Prefix=self.prefix):
                for obj in page.get("Contents", []):
                    name = obj["Key"][len(self.prefix) :]
                    if "/" in name or not name.lower().endswith(".pdf"):
                        continue  # only direct children that are PDFs
                    try:
                        doc_id = validate_doc_id(name[: -len(".pdf")])
                    except ValueError:
                        continue
                    docs.append(StoredDoc(doc_id, obj["ETag"].strip('"'), int(obj["Size"])))
        except self.client.exceptions.ClientError as error:
            raise StorageError(f"Cannot list s3://{self.bucket}/{self.prefix}: {error}") from error
        return sorted(docs, key=lambda d: d.doc_id)

    def read(self, doc_id: str) -> bytes:
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=self._key(doc_id))
        except self.client.exceptions.NoSuchKey as error:
            raise DocumentNotFound(doc_id) from error
        return response["Body"].read()

    def write(self, doc_id: str, data: bytes) -> StoredDoc:
        response = self.client.put_object(
            Bucket=self.bucket,
            Key=self._key(doc_id),
            Body=data,
            ContentType="application/pdf",
            ServerSideEncryption="AES256",
        )
        return StoredDoc(doc_id, response["ETag"].strip('"'), len(data))

    def delete(self, doc_id: str) -> bool:
        key = self._key(doc_id)
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
        except self.client.exceptions.ClientError as error:
            code = str(error.response.get("Error", {}).get("Code", ""))
            if code in {"404", "NoSuchKey", "NotFound"}:
                return False
            raise StorageError(f"S3 error checking {key}: {error}") from error
        self.client.delete_object(Bucket=self.bucket, Key=key)
        return True
