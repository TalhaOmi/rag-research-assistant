import io
import json
from types import SimpleNamespace

import httpx
import pytest

from paper_assistant.embedders import BedrockEmbedder, get_embedder
from paper_assistant.generate import ANSWER_TOOL
from paper_assistant.llm import CachedProvider, DiskCache, get_provider
from paper_assistant.perf import format_cost, format_ms, percentile, summarise
from paper_assistant.pricing import cost_usd
from paper_assistant.providers.anthropic import AnthropicProvider
from paper_assistant.providers.base import (
    ProviderConfigError,
    ProviderError,
    Usage,
    extract_json_object,
)
from paper_assistant.providers.bedrock import BedrockProvider
from paper_assistant.providers.ollama import OllamaProvider

from .conftest import FakeClient, FakeProvider

ANSWER = {
    "answerable": True,
    "answer": "Fact [a, p.1].",
    "citations": [{"paper_id": "a", "page": 1}],
}
CALL = {"system": "be strict", "user": "Question: q", "tool": ANSWER_TOOL}


# --- Anthropic -------------------------------------------------------------------------------


def test_anthropic_forces_the_tool_and_reports_usage():
    client = FakeClient(ANSWER, usage=SimpleNamespace(input_tokens=11, output_tokens=7))
    result = AnthropicProvider("claude-test", client=client).complete(**CALL)
    assert result.payload == ANSWER
    assert result.usage == Usage(11, 7)
    assert (result.provider, result.model, result.cached) == ("anthropic", "claude-test", False)
    sent = client.calls[0]
    assert sent["tool_choice"] == {"type": "tool", "name": "submit_answer"}
    assert sent["tools"] == [ANSWER_TOOL]
    assert sent["system"] == "be strict"
    assert "temperature" not in sent  # newer models may reject it


def test_anthropic_without_a_key_says_how_to_fix_it(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ProviderConfigError, match="PROVIDER=ollama"):
        AnthropicProvider("m").complete(**CALL)


def test_anthropic_sdk_errors_become_provider_errors():
    class Broken:
        messages = SimpleNamespace(create=lambda **_: (_ for _ in ()).throw(RuntimeError("503")))

    with pytest.raises(ProviderError, match="503"):
        AnthropicProvider("m", client=Broken()).complete(**CALL)


def test_anthropic_missing_tool_call_is_an_error():
    client = SimpleNamespace(
        messages=SimpleNamespace(create=lambda **_: SimpleNamespace(content=[]))
    )
    with pytest.raises(ProviderError, match="tool call"):
        AnthropicProvider("m", client=client).complete(**CALL)


# --- Ollama (HTTP mocked with httpx.MockTransport) ---------------------------------------------


def ollama(handler, **kwargs):
    return OllamaProvider(
        "llama-test", "http://ollama.test", transport=httpx.MockTransport(handler), **kwargs
    )


def chat_reply(content, prompt=50, out=9, status=200):
    return httpx.Response(
        status,
        json={"message": {"content": content}, "prompt_eval_count": prompt, "eval_count": out},
    )


def test_ollama_sends_the_schema_as_format_and_maps_usage():
    seen = {}

    def handler(request):
        seen["path"], seen["body"] = request.url.path, json.loads(request.content)
        return chat_reply(json.dumps(ANSWER))

    result = ollama(handler, num_ctx=4096).complete(**CALL)
    body = seen["body"]
    assert seen["path"] == "/api/chat"
    assert body["model"] == "llama-test" and body["stream"] is False
    assert body["format"] == ANSWER_TOOL["input_schema"]
    assert body["options"]["num_ctx"] == 4096  # Ollama's default window would truncate prompts
    assert body["options"]["temperature"] == 0
    assert body["messages"][0]["role"] == "system" and "be strict" in body["messages"][0]["content"]
    assert "JSON" in body["messages"][0]["content"]
    assert body["messages"][1] == {"role": "user", "content": "Question: q"}
    assert result.payload == ANSWER
    assert result.usage == Usage(50, 9)
    assert result.provider == "ollama" and result.latency_ms >= 0


def test_ollama_retries_when_the_model_returns_invalid_json():
    replies = iter([chat_reply("Sure! here you go", 40, 5), chat_reply(json.dumps(ANSWER), 40, 6)])
    result = ollama(lambda request: next(replies)).complete(**CALL)
    assert result.payload == ANSWER
    assert result.usage == Usage(80, 11)  # both attempts are billed in tokens


def test_ollama_gives_up_after_the_retry_budget():
    with pytest.raises(ProviderError, match="valid JSON"):
        ollama(lambda request: chat_reply("not json"), retries=1).complete(**CALL)


def test_ollama_accepts_json_wrapped_in_prose():
    wrapped = "Here it is:\n```json\n" + json.dumps(ANSWER) + "\n```"
    assert ollama(lambda request: chat_reply(wrapped)).complete(**CALL).payload == ANSWER


def test_ollama_not_running_gives_an_actionable_message():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ProviderError, match="ollama serve"):
        ollama(handler).complete(**CALL)


def test_ollama_unknown_model_says_to_pull_it():
    with pytest.raises(ProviderError, match="ollama pull llama-test"):
        ollama(lambda request: httpx.Response(404, json={"error": "model not found"})).complete(
            **CALL
        )


def test_ollama_server_error_is_a_provider_error():
    with pytest.raises(ProviderError, match="500"):
        ollama(lambda request: httpx.Response(500, text="boom")).complete(**CALL)


# --- Bedrock ----------------------------------------------------------------------------------


class FakeBedrock:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.calls = response, error, []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


def tool_use_response(payload):
    return {
        "output": {
            "message": {"content": [{"toolUse": {"name": "submit_answer", "input": payload}}]}
        },
        "usage": {"inputTokens": 21, "outputTokens": 8},
    }


def test_bedrock_uses_converse_with_a_forced_tool_choice():
    client = FakeBedrock(tool_use_response(ANSWER))
    result = BedrockProvider("model-x", client=client).complete(**CALL, max_tokens=300)
    sent = client.calls[0]
    assert sent["modelId"] == "model-x"
    assert sent["system"] == [{"text": "be strict"}]
    assert sent["messages"] == [{"role": "user", "content": [{"text": "Question: q"}]}]
    assert sent["toolConfig"]["toolChoice"] == {"tool": {"name": "submit_answer"}}
    spec = sent["toolConfig"]["tools"][0]["toolSpec"]
    assert spec["inputSchema"] == {"json": ANSWER_TOOL["input_schema"]}
    assert sent["inferenceConfig"] == {"maxTokens": 300}
    assert result.payload == ANSWER and result.usage == Usage(21, 8)
    assert (result.provider, result.model) == ("bedrock", "model-x")


def test_bedrock_needs_an_explicit_model_id(monkeypatch):
    monkeypatch.delenv("BEDROCK_MODEL_ID", raising=False)
    with pytest.raises(ProviderConfigError, match="BEDROCK_MODEL_ID"):
        BedrockProvider(client=FakeBedrock())


def test_bedrock_reads_the_model_id_from_the_environment(monkeypatch):
    monkeypatch.setenv("BEDROCK_MODEL_ID", "from-env")
    assert BedrockProvider(client=FakeBedrock()).model == "from-env"


def test_bedrock_api_errors_become_provider_errors():
    client = FakeBedrock(error=RuntimeError("AccessDeniedException"))
    with pytest.raises(ProviderError, match="AccessDenied"):
        BedrockProvider("m", client=client).complete(**CALL)


def test_bedrock_reply_without_a_tool_call_is_an_error():
    client = FakeBedrock({"output": {"message": {"content": [{"text": "hi"}]}}})
    with pytest.raises(ProviderError, match="tool call"):
        BedrockProvider("m", client=client).complete(**CALL)


# --- Bedrock embeddings --------------------------------------------------------------------------


class FakeRuntime:
    def __init__(self):
        self.calls = []

    def invoke_model(self, **kwargs):
        self.calls.append(kwargs)
        text = json.loads(kwargs["body"])["inputText"]
        vector = [float(len(text)), 1.0]  # the text length identifies which call produced it
        return {"body": io.BytesIO(json.dumps({"embedding": vector}).encode())}


def test_bedrock_embedder_requests_normalised_vectors_and_keeps_order():
    runtime = FakeRuntime()
    embedder = BedrockEmbedder(client=runtime, dimensions=256, workers=4)
    texts = ["a" * n for n in range(1, 12)]
    vectors = embedder.embed_documents(texts)
    assert [v[0] for v in vectors] == [float(n) for n in range(1, 12)]  # order preserved
    body = json.loads(runtime.calls[0]["body"])
    assert body["normalize"] is True and body["dimensions"] == 256
    assert runtime.calls[0]["modelId"] == "amazon.titan-embed-text-v2:0"
    assert embedder.embed_query("abc") == [3.0, 1.0]
    assert embedder.name == "bedrock"


def test_bedrock_embedder_errors_are_clear():
    class Broken:
        def invoke_model(self, **kwargs):
            raise RuntimeError("ThrottlingException")

    with pytest.raises(RuntimeError, match="Throttling"):
        BedrockEmbedder(client=Broken()).embed_query("x")


def test_unknown_embedder_lists_the_choices():
    with pytest.raises(ValueError, match="bedrock"):
        get_embedder("nope")


# --- factory and cache ------------------------------------------------------------------------


def test_factory_builds_the_requested_provider():
    assert get_provider("ollama", model="m").model == "m"
    assert get_provider("anthropic", model="c").name == "anthropic"  # lazy: no key needed yet


def test_factory_rejects_unknown_providers():
    with pytest.raises(ProviderConfigError, match="ollama, anthropic, bedrock"):
        get_provider("openai")


def test_factory_default_is_the_local_provider(monkeypatch):
    monkeypatch.setattr("paper_assistant.config.PROVIDER", "ollama")
    assert get_provider().name == "ollama"


def test_cached_provider_replays_identical_requests(tmp_path):
    inner = FakeProvider(ANSWER, usage=Usage(30, 4))
    cached = CachedProvider(inner, DiskCache(tmp_path))
    first = cached.complete(**CALL)
    second = cached.complete(**CALL)
    assert len(inner.calls) == 1
    assert (first.cached, second.cached) == (False, True)
    assert second.payload == ANSWER
    assert second.usage == Usage(30, 4) and second.latency_ms == first.latency_ms
    cached.complete(**{**CALL, "user": "Question: other"})
    assert len(inner.calls) == 2


def test_cache_keys_separate_models(tmp_path):
    one, two = FakeProvider(ANSWER), FakeProvider(ANSWER)
    two.model = "fake-2"
    cache = DiskCache(tmp_path)
    CachedProvider(one, cache).complete(**CALL)
    assert CachedProvider(two, cache).complete(**CALL).cached is False


# --- json extraction, pricing, perf ---------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "no braces", "[1, 2]", "{broken"])
def test_extract_json_object_rejects_non_objects(text):
    with pytest.raises(ValueError):
        extract_json_object(text)


def test_local_models_are_free_and_unset_prices_are_unknown(monkeypatch):
    for name in ("ANTHROPIC_INPUT_PRICE_PER_MTOK", "ANTHROPIC_OUTPUT_PRICE_PER_MTOK"):
        monkeypatch.delenv(name, raising=False)
    assert cost_usd("ollama", Usage(1000, 1000)) == 0.0
    assert cost_usd("anthropic", Usage(1000, 1000)) is None  # never guess a price


def test_cost_uses_prices_from_the_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_INPUT_PRICE_PER_MTOK", "2")
    monkeypatch.setenv("ANTHROPIC_OUTPUT_PRICE_PER_MTOK", "10")
    assert cost_usd("anthropic", Usage(500_000, 100_000)) == pytest.approx(2.0)


def test_half_configured_prices_are_unknown(monkeypatch):
    monkeypatch.setenv("BEDROCK_INPUT_PRICE_PER_MTOK", "1")
    monkeypatch.delenv("BEDROCK_OUTPUT_PRICE_PER_MTOK", raising=False)
    assert cost_usd("bedrock", Usage(10, 10)) is None


@pytest.mark.parametrize("bad", ["free", "-1"])
def test_bad_prices_fail_loudly(monkeypatch, bad):
    monkeypatch.setenv("ANTHROPIC_INPUT_PRICE_PER_MTOK", bad)
    monkeypatch.setenv("ANTHROPIC_OUTPUT_PRICE_PER_MTOK", "1")
    with pytest.raises(ValueError, match="ANTHROPIC_INPUT_PRICE_PER_MTOK"):
        cost_usd("anthropic", Usage(1, 1))


def test_percentiles_interpolate():
    assert percentile([], 50) is None
    assert percentile([5], 95) == 5
    assert percentile([10, 20, 30, 40], 50) == 25
    assert percentile([0, 100], 95) == pytest.approx(95)


def test_summary_total_cost_is_none_unless_every_call_has_a_cost():
    calls = [
        {"latency_ms": 100, "input_tokens": 10, "output_tokens": 2, "cost_usd": 0.5},
        {"latency_ms": 300, "input_tokens": 30, "output_tokens": 4, "cost_usd": None},
    ]
    summary = summarise(calls)
    assert summary["n"] == 2 and summary["latency_p50_ms"] == 200
    assert summary["mean_input_tokens"] == 20 and summary["total_cost_usd"] is None
    calls[1]["cost_usd"] = 0.25
    assert summarise(calls)["total_cost_usd"] == 0.75
    assert summarise([])["total_cost_usd"] is None


def test_formatting():
    assert format_cost(None) == "n/a" and format_cost(0.0) == "$0 (local)"
    assert format_cost(0.0012) == "$0.0012" and format_cost(1.5) == "$1.500"
    assert format_ms(None) == "n/a" and format_ms(1234.4) == "1,234 ms"
