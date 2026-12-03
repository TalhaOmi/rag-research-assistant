from paper_assistant.generate import REFUSAL, Answer, Citation
from paper_assistant.judge import cited_passages, judge_faithfulness, lexical_faithfulness

from .conftest import FakeProvider, make_hit


def make_answer(text="Claim one [a, p.1]."):
    hits = [make_hit("a", 1, "alpha text"), make_hit("b", 2, "beta text")]
    return Answer("q", text, True, [Citation("a", 1)], [], hits)


def test_only_cited_passages_are_shown_to_the_judge():
    passages = cited_passages(make_answer())
    assert len(passages) == 1 and "alpha text" in passages[0]


def test_faithfulness_is_fraction_of_supported_claims():
    provider = FakeProvider(
        {
            "claims": [
                {"claim": "c1", "supported": True},
                {"claim": "c2", "supported": True},
                {"claim": "c3", "supported": False},
                {"claim": "c4", "supported": True},
            ]
        }
    )
    verdict = judge_faithfulness(make_answer(), provider)
    assert verdict.faithfulness == 0.75
    assert verdict.method == "llm"
    assert verdict.usage.input_tokens == 100  # judge tokens are tracked too


def test_no_claims_counts_as_fully_faithful():
    verdict = judge_faithfulness(make_answer(), FakeProvider({"claims": []}))
    assert verdict.faithfulness == 1.0


def test_malformed_judge_output_does_not_crash():
    assert judge_faithfulness(make_answer(), FakeProvider({"claims": "nope"})).faithfulness == 1.0


# --- offline (lexical) judge ---------------------------------------------------------------


def lexical_answer(answer_text, passage):
    hits = [make_hit("a", 1, passage)]
    return Answer("q", answer_text, True, [Citation("a", 1)], [], hits)


def test_no_provider_means_the_offline_judge_runs_without_any_llm_call():
    answer = lexical_answer(
        "LIME fits a local linear surrogate model [a, p.1].",
        "LIME fits a local linear surrogate model around one prediction.",
    )
    verdict = judge_faithfulness(answer)
    assert verdict.method == "lexical"
    assert verdict.faithfulness == 1.0
    assert verdict.usage.total == 0


def test_lexical_judge_flags_a_claim_the_passage_does_not_contain():
    answer = lexical_answer(
        "LIME fits a local linear surrogate model [a, p.1]. "
        "It was invented by Marie Curie in nineteen ten [a, p.1].",
        "LIME fits a local linear surrogate model around one prediction.",
    )
    verdict = lexical_faithfulness(answer)
    assert verdict.faithfulness == 0.5
    assert [c["supported"] for c in verdict.claims] == [True, False]


def test_lexical_judge_requires_numbers_to_match():
    answer = lexical_answer(
        "The model has 70 billion parameters [a, p.1].",
        "The model has 7 billion parameters in its largest version.",
    )
    assert lexical_faithfulness(answer, threshold=0.9).faithfulness == 0.0


def test_lexical_judge_ignores_citation_markers_and_tiny_fragments():
    answer = lexical_answer("Yes [a, p.1].", "anything at all here")
    assert lexical_faithfulness(answer).claims == []


def test_refusal_makes_no_claims():
    answer = Answer("q", REFUSAL, False, [], [], [])
    assert lexical_faithfulness(answer).faithfulness == 1.0
