"""Anthropic (Claude) via a forced tool call, which guarantees arguments that match the schema."""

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


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, model: str | None = None, client=None):
        self.model = model or config.ANTHROPIC_MODEL
        self._client = client

    @property
    def client(self):
        if self._client is None:
            if not os.getenv("ANTHROPIC_API_KEY"):
                raise ProviderConfigError(
                    "ANTHROPIC_API_KEY is not set. Put it in .env (never commit that file), "
                    "or use the free local provider: PROVIDER=ollama."
                )
            try:
                from anthropic import Anthropic
            except ImportError as error:
                raise ProviderConfigError(
                    "The anthropic package is not installed. Run: pip install -e '.[anthropic]'"
                ) from error
            self._client = Anthropic()
        return self._client

    def complete(self, *, system: str, user: str, tool: dict, max_tokens: int = 1024) -> Completion:
        client = self.client
        started = time.perf_counter()
        try:
            # No `temperature`: newer models may reject it, and the forced tool call already
            # keeps the output shape stable.
            response = client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                tools=[tool],
                tool_choice={"type": "tool", "name": tool["name"]},
            )
        except ProviderError:
            raise
        except Exception as error:  # noqa: BLE001 - SDK raises many error types
            raise ProviderError(f"Anthropic request failed: {error}") from error
        latency_ms = (time.perf_counter() - started) * 1000

        for block in response.content:
            if getattr(block, "type", None) == "tool_use" and block.name == tool["name"]:
                usage = getattr(response, "usage", None)
                return Completion(
                    payload=dict(block.input),
                    usage=Usage(
                        int(getattr(usage, "input_tokens", 0) or 0),
                        int(getattr(usage, "output_tokens", 0) or 0),
                    ),
                    latency_ms=latency_ms,
                    provider=self.name,
                    model=self.model,
                )
        raise ProviderError("Model did not return the expected tool call")
