"""Ollama: run an open model locally for free.

Structured output uses Ollama's `format` field, which takes a JSON schema and constrains the
decoder to produce JSON matching it (the local equivalent of a forced tool call). Even so,
small models can return odd values inside valid JSON; `generate.normalise_payload` copes.
"""

from __future__ import annotations

import json
import time

import httpx

from paper_assistant import config
from paper_assistant.providers.base import (
    Completion,
    LLMProvider,
    ProviderError,
    Usage,
    extract_json_object,
)


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        *,
        timeout: float = 300.0,  # a CPU-only 3B model can take a while
        retries: int = 1,  # extra attempts when the output is not parseable JSON
        num_ctx: int | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.model = model or config.OLLAMA_MODEL
        self.host = (host or config.OLLAMA_HOST).rstrip("/")
        self.retries = retries
        self.num_ctx = num_ctx or config.OLLAMA_NUM_CTX
        self._http = httpx.Client(base_url=self.host, timeout=timeout, transport=transport)

    def _chat(self, body: dict) -> dict:
        try:
            response = self._http.post("/api/chat", json=body)
        except httpx.ConnectError as error:
            raise ProviderError(
                f"Cannot reach Ollama at {self.host}. Start it with `ollama serve` "
                f"(or `docker compose up ollama`), then `ollama pull {self.model}`."
            ) from error
        except httpx.HTTPError as error:
            raise ProviderError(f"Ollama request failed: {error}") from error
        if response.status_code == 404:
            raise ProviderError(
                f"Ollama has no model '{self.model}'. Run: ollama pull {self.model}"
            )
        if response.status_code >= 400:
            raise ProviderError(f"Ollama returned {response.status_code}: {response.text[:300]}")
        try:
            return response.json()
        except ValueError as error:
            raise ProviderError("Ollama returned a non-JSON response") from error

    def complete(self, *, system: str, user: str, tool: dict, max_tokens: int = 1024) -> Completion:
        schema = tool["input_schema"]
        guided_system = (
            f"{system}\n\nReply with ONE JSON object that matches this JSON schema and nothing "
            f"else:\n{json.dumps(schema)}"
        )
        body = {
            "model": self.model,
            "stream": False,
            "format": schema,
            "messages": [
                {"role": "system", "content": guided_system},
                {"role": "user", "content": user},
            ],
            # temperature 0: repeatable answers, which also makes evals comparable between runs.
            "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": self.num_ctx},
        }

        started = time.perf_counter()
        usage = Usage()
        last_error: Exception | None = None
        for _ in range(self.retries + 1):
            data = self._chat(body)
            usage = usage + Usage(
                int(data.get("prompt_eval_count") or 0), int(data.get("eval_count") or 0)
            )
            content = (data.get("message") or {}).get("content", "")
            try:
                payload = extract_json_object(content)
            except ValueError as error:
                last_error = error
                continue
            return Completion(
                payload=payload,
                usage=usage,
                latency_ms=(time.perf_counter() - started) * 1000,
                provider=self.name,
                model=self.model,
            )
        raise ProviderError(
            f"Ollama model '{self.model}' did not return valid JSON after "
            f"{self.retries + 1} attempt(s): {last_error}"
        )
