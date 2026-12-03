"""Provider factory and disk cache. The interface itself lives in `providers/base.py`.

Why a cache? Evals re-run the same prompts many times while you change one thing. Caching by a
hash of (provider, model, prompt, tool) makes reruns free and repeatable. A cached completion
keeps the usage and latency of the original call and is flagged `cached=True`.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from paper_assistant import config
from paper_assistant.providers.base import (
    Completion,
    LLMProvider,
    ProviderConfigError,
    ProviderError,
    Usage,
)

__all__ = [
    "CachedProvider",
    "Completion",
    "DiskCache",
    "LLMProvider",
    "ProviderConfigError",
    "ProviderError",
    "Usage",
    "get_provider",
]


class DiskCache:
    def __init__(self, directory: Path | None = None):
        self.directory = Path(directory or config.CACHE_DIR / "llm")
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.directory / f"{hashlib.sha256(key.encode()).hexdigest()}.json"

    def get(self, key: str) -> Any | None:
        path = self._path(key)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def set(self, key: str, value: Any) -> None:
        self._path(key).write_text(json.dumps(value), encoding="utf-8")


class CachedProvider(LLMProvider):
    """Wrap any provider so identical requests are answered from disk."""

    def __init__(self, inner: LLMProvider, cache: DiskCache):
        self.inner, self.cache = inner, cache
        self.name, self.model = inner.name, inner.model

    def complete(self, *, system: str, user: str, tool: dict, max_tokens: int = 1024) -> Completion:
        key = json.dumps([self.name, self.model, system, user, tool, max_tokens], sort_keys=True)
        if (hit := self.cache.get(key)) is not None:
            return Completion(
                payload=hit["payload"],
                usage=Usage(**hit["usage"]),
                latency_ms=hit["latency_ms"],
                provider=self.name,
                model=self.model,
                cached=True,
            )
        result = self.inner.complete(system=system, user=user, tool=tool, max_tokens=max_tokens)
        self.cache.set(
            key,
            {
                "payload": result.payload,
                "usage": {
                    "input_tokens": result.usage.input_tokens,
                    "output_tokens": result.usage.output_tokens,
                },
                "latency_ms": result.latency_ms,
            },
        )
        return result


def get_provider(
    name: str | None = None, *, model: str | None = None, cache: DiskCache | None = None
) -> LLMProvider:
    """Build the provider called `name` (default: the PROVIDER setting)."""
    name = (name or config.PROVIDER).lower()
    if name == "ollama":
        from paper_assistant.providers.ollama import OllamaProvider

        provider: LLMProvider = OllamaProvider(model)
    elif name == "anthropic":
        from paper_assistant.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(model)
    elif name == "bedrock":
        from paper_assistant.providers.bedrock import BedrockProvider

        provider = BedrockProvider(model)
    else:
        raise ProviderConfigError(
            f"Unknown provider {name!r}. Choose one of: {', '.join(config.PROVIDERS)}"
        )
    return CachedProvider(provider, cache) if cache is not None else provider


def configured_model(name: str) -> str:
    """The model name a provider would use, without constructing it."""
    return {
        "ollama": config.OLLAMA_MODEL,
        "anthropic": config.ANTHROPIC_MODEL,
        "bedrock": os.getenv("BEDROCK_MODEL_ID", "(BEDROCK_MODEL_ID not set)"),
    }[name]
