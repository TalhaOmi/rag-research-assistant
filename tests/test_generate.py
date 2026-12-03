import pytest

from paper_assistant.generate import (
    REFUSAL,
    SYSTEM_PROMPT,
    Citation,
    answer_question,
    build_prompt,
    normalise_payload,
)

from .conftest import FakeProvider


def test_prompt_lists_sources_with_ids_and_pages(hits):
    prompt = build_prompt("What is SHAP?", hits, {"2304.01543v1": "A Review"})
    assert "[S1] paper_id: 2304.01543v1 | page: 4 | title: A Review" in prompt
    assert "Question: What is SHAP?" in prompt


def test_system_prompt_demands_refusal_and_citations():
    assert "Not in the sources." in SYSTEM_PROMPT
    assert "[paper_id, p.N]" in SYSTEM_PROMPT


def test_grounded_answer_keeps_valid_citations(hits):
    provider = FakeProvider(
        {
            "answerable": True,
            "answer": "SHAP explains predictions [2304.01543v1, p.4].",
            "citations": [{"paper_id": "2304.01543v1", "page": 4}],
        }
    )
    result = answer_question("What is SHAP?", hits, provider)
    assert result.answerable
    assert result.citations == [Citation("2304.01543v1", 4)]
    assert result.invalid_citations == []


def test_model_declining_returns_refusal(hits):
    provider = FakeProvider({"answerable": False, "answer": "whatever", "citations": []})
    result = answer_question("Who won the 2022 World Cup?", hits, provider)
    assert not result.answerable
    assert result.answer == REFUSAL
    assert result.citations == []


def test_hallucinated_citation_is_flagged_and_dropped(hits):
    provider = FakeProvider(
        {
            "answerable": True,
            "answer": "Fact [2304.01543v1, p.4] and another [2304.01543v1, p.19].",
            "citations": [{"paper_id": "2304.01543v1", "page": 4}],
        }
    )
    result = answer_question("q", hits, provider)
    assert result.citations == [Citation("2304.01543v1", 4)]
    assert result.invalid_citations == [Citation("2304.01543v1", 19)]


def test_answer_with_only_invalid_citations_becomes_refusal(hits):
    provider = FakeProvider(
        {
            "answerable": True,
            "answer": "Confident claim [9999.99999v1, p.1].",
            "citations": [{"paper_id": "9999.99999v1", "page": 1}],
        }
    )
    result = answer_question("q", hits, provider)
    assert not result.answerable
    assert result.answer == REFUSAL
    assert result.invalid_citations == [Citation("9999.99999v1", 1)]


def test_answer_without_any_citation_becomes_refusal(hits):
    provider = FakeProvider({"answerable": True, "answer": "Unsupported claim.", "citations": []})
    assert answer_question("q", hits, provider).answer == REFUSAL


def test_malformed_citation_objects_are_ignored(hits):
    provider = FakeProvider(
        {
            "answerable": True,
            "answer": "Fact [2304.01543v1, p.4].",
            "citations": [{"paper_id": "2304.01543v1"}, "junk", {"paper_id": "x", "page": "abc"}],
        }
    )
    result = answer_question("q", hits, provider)
    assert result.citations == [Citation("2304.01543v1", 4)]


def test_no_hits_means_refusal_without_calling_the_model():
    provider = FakeProvider({})
    result = answer_question("q", [], provider)
    assert result.answer == REFUSAL
    assert provider.calls == []


def test_forces_the_answer_tool(hits):
    provider = FakeProvider({"answerable": False, "answer": "", "citations": []})
    answer_question("q", hits, provider)
    assert provider.calls[0]["tool"] == "submit_answer"


def test_usage_latency_and_model_are_recorded(hits):
    provider = FakeProvider(
        {
            "answerable": True,
            "answer": "SHAP explains predictions [2304.01543v1, p.4].",
            "citations": [],
        }
    )
    result = answer_question("q", hits, provider)
    assert result.usage.input_tokens == 100 and result.usage.output_tokens == 20
    assert result.latency_ms == 12.0
    assert (result.provider, result.model) == ("fake", "fake-1")
    # the inline marker alone is enough: citations may be missing from a weak local model
    assert result.citations == [Citation("2304.01543v1", 4)]


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        # a small local model that returns strings where types are expected
        (
            {"answerable": "true", "answer": "Fact.", "citations": ["2304.01543v1, p.4"]},
            (True, "Fact.", [Citation("2304.01543v1", 4)]),
        ),
        (
            {"answerable": "false", "answer": None, "citations": None},
            (False, "", []),
        ),
        (
            {"answerable": True, "answer": 42, "citations": [{"doc_id": "x", "page": "7"}]},
            (True, "42", [Citation("x", 7)]),
        ),
        ({"answer": "no answerable field"}, (False, "no answerable field", [])),
        (
            {"answerable": True, "answer": "t", "citations": "2304.01543v1"},  # not a list
            (True, "t", []),
        ),
    ],
)
def test_normalise_payload_repairs_sloppy_model_output(payload, expected):
    assert normalise_payload(payload) == expected


def test_local_model_answer_with_string_fields_still_validates(hits):
    provider = FakeProvider(
        {
            "answerable": "true",
            "answer": "SHAP [2304.01543v1, p.4].",
            "citations": ["[2304.01543v1, p.4]"],
        }
    )
    result = answer_question("q", hits, provider)
    assert result.answerable and result.citations == [Citation("2304.01543v1", 4)]
