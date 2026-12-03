"""The one interface every LLM backend implements.

The rest of the application only ever calls `provider.complete(...)` and reads a `Completion`.
It never imports a vendor SDK, so swapping Anthropic for a local model is a config change.

All providers do the same job: take a system prompt, a user prompt and a tool (a JSON schema),
and return the JSON arguments the model produced for that schema, plus token usage and latency.
How each backend forces structured output differs (a forced tool call, a JSON-schema `format`
constraint), but that is hidden behind this interface.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass


class ProviderError(RuntimeError):
    """The backend failed (network, auth, bad response). Messages say how to fix it."""


class ProviderConfigError(ProviderError):
    """The provider is not configured (missing key, model id or package)."""


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens
        )

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class Completion:
    payload: dict  # the structured answer, matching the tool's input_schema
    usage: Usage
    latency_ms: float
    provider: str
    model: str
    cached: bool = False  # True: replayed from the disk cache (usage/latency are the originals)


class LLMProvider(ABC):
    name: str
    model: str

    @abstractmethod
    def complete(self, *, system: str, user: str, tool: dict, max_tokens: int = 1024) -> Completion:
        """Run one prompt and return the structured payload."""


def extract_json_object(text: str) -> dict:
    """Parse a JSON object from model text.

    Constrained decoding normally returns clean JSON, but small local models sometimes wrap it
    in prose or a code fence. Try the whole string first, then the outermost {...} span.
    """
    text = text.strip()
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("no JSON object found in model output")
