"""Amazon Bedrock through the Converse API, which has one request shape for every model family.

Structured output uses `toolConfig` with `toolChoice` set to the tool, as with Anthropic. Not
every Bedrock model supports a forced tool choice; if yours does not, Bedrock returns a
validation error that is passed through in the ProviderError.
"""

from __future__ import annotations

import os
import time

from paper_assistant import config
from paper_assistant.providers.base import (
    Completion,
    LLMProvider,
    ProviderConfigError,
    ProviderError,
    Usage,
)


def make_bedrock_client(region: str | None = None):
    try:
        import boto3
    except ImportError as error:
        raise ProviderConfigError(
            "boto3 is not installed. Run: pip install -e '.[bedrock]'"
        ) from error
    return boto3.client("bedrock-runtime", region_name=region or config.BEDROCK_REGION)


class BedrockProvider(LLMProvider):
    name = "bedrock"

    def __init__(self, model_id: str | None = None, region: str | None = None, client=None):
        model_id = model_id or os.getenv("BEDROCK_MODEL_ID")
        if not model_id:
            raise ProviderConfigError(
                "BEDROCK_MODEL_ID is not set. Choose a model enabled in your AWS account and "
                "region (for example an inference-profile id) and set it in .env."
            )
        self.model = model_id
        self._region = region
        self._client = client

    @property
    def client(self):
        if self._client is None:
            self._client = make_bedrock_client(self._region)
        return self._client

    def complete(self, *, system: str, user: str, tool: dict, max_tokens: int = 1024) -> Completion:
        client = self.client
        started = time.perf_counter()
        try:
            response = client.converse(
                modelId=self.model,
                system=[{"text": system}],
                messages=[{"role": "user", "content": [{"text": user}]}],
                inferenceConfig={"maxTokens": max_tokens},
                toolConfig={
                    "tools": [
                        {
                            "toolSpec": {
                                "name": tool["name"],
                                "description": tool.get("description", ""),
                                "inputSchema": {"json": tool["input_schema"]},
                            }
                        }
                    ],
                    "toolChoice": {"tool": {"name": tool["name"]}},
                },
            )
        except Exception as error:  # noqa: BLE001 - botocore raises ClientError, BotoCoreError, ...
            raise ProviderError(f"Bedrock request failed: {error}") from error
        latency_ms = (time.perf_counter() - started) * 1000

        for block in response.get("output", {}).get("message", {}).get("content", []):
            use = block.get("toolUse")
            if use and use.get("name") == tool["name"]:
                usage = response.get("usage", {})
                return Completion(
                    payload=dict(use.get("input") or {}),
                    usage=Usage(
                        int(usage.get("inputTokens", 0) or 0),
                        int(usage.get("outputTokens", 0) or 0),
                    ),
                    latency_ms=latency_ms,
                    provider=self.name,
                    model=self.model,
                )
        raise ProviderError("Bedrock model did not return the expected tool call")
