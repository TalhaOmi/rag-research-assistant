import pytest

from evals.run_eval import EvalConfig, evaluate
from paper_assistant.embedders import HashingEmbedder
from paper_assistant.generate import REFUSAL, Citation
from paper_assistant.index import IndexMismatchError, build_index
from paper_assistant.ingest import Chunk
from paper_assistant.pipeline import Assistant
from paper_assistant.providers.base import ProviderError
from paper_assistant.retrieve import HybridRetriever

from .conftest import FakeProvider

CHUNKS = [
    Chunk(
        "2001.00001v1:p3:c0",
        "2001.00001v1",
        3,
        "LIME explains single predictions using a local linear surrogate model",
    ),
    Chunk(
        "2001.00002v1:p5:c0",
        "2001.00002v1",
        5,
        "Counterfactual explanations show the smallest change that flips the decision",
    ),
    Chunk(
        "2001.00003v1:p2:c0",
        "2001.00003v1",
        2,
        "Saliency maps highlight the pixels that influenced the classifier",
    ),
]


def routing(tool: str, user: str) -> dict:
    """Fake LLM: answers questions that mention LIME, refuses everything else, and judges
    every claim as supported."""
    if tool == "submit_answer":
        if "LIME" in user.split("Question:")[-1]:
            return {
                "answerable": True,
                "answer": "LIME fits a local surrogate [2001.00001v1, p.3].",
                "citations": [{"paper_id": "2001.00001v1", "page": 3}],
            }
        return {"answerable": False, "answer": REFUSAL, "citations": []}
    return {"claims": [{"claim": "LIME fits a local surrogate", "supported": True}]}


@pytest.fixture
def index_dir(tmp_path):
    build_index(CHUNKS, HashingEmbedder(), tmp_path / "idx")
    return tmp_path / "idx"


def make_assistant(index_dir, **kwargs):
    return Assistant(
        index_dir, embedder=HashingEmbedder(), provider=FakeProvider(router=routing), **kwargs
    )


def test_assistant_answers_with_validated_citation(index_dir):
    result = make_assistant(index_dir).ask("What does LIME do?", k=3)
    assert result.answerable
    assert result.citations == [Citation("2001.00001v1", 3)]
    assert result.invalid_citations == []
    assert result.retrieval_ms > 0 and result.usage.total == 120


def test_assistant_refuses_when_model_declines(index_dir):
    result = make_assistant(index_dir).ask("Who won the World Cup?", k=3)
    assert not result.answerable
    assert result.answer == REFUSAL


def test_missing_index_raises_clear_error_and_creates_nothing(tmp_path):
    assistant = Assistant(tmp_path / "nope", embedder=HashingEmbedder(), provider=FakeProvider())
    with pytest.raises(FileNotFoundError, match="build-index"):
        assistant.retriever  # noqa: B018
    assert not (tmp_path / "nope").exists()


def test_inconsistent_index_is_reported_not_silently_used(index_dir):
    assistant = make_assistant(index_dir)
    assistant.manager.store.delete(["2001.00001v1:p3:c0"])  # vector gone, chunk still listed
    with pytest.raises(IndexMismatchError, match="vectors"):
        assistant.retriever  # noqa: B018


def test_eval_retrieval_and_generation_metrics(index_dir):
    retriever = HybridRetriever.from_index_dir(index_dir, HashingEmbedder())
    questions = [
        {
            "id": "a1",
            "question": "What does LIME do?",
            "answerable": True,
            "gold": {"paper_id": "2001.00001v1", "page": 3, "evidence": "local linear surrogate"},
        },
        {"id": "u1", "question": "Who won the World Cup?", "answerable": False, "gold": None},
    ]
    deps = {"provider": FakeProvider(router=routing), "judge": None, "titles": {}}
    result = evaluate(EvalConfig("t"), questions, retriever, True, deps)
    assert result["hit@5"] == 1.0
    assert result["mrr"] == 1.0
    assert result["refusal_accuracy"] == 1.0
    assert result["citation_paper"] == 1.0
    assert result["citation_page"] == 1.0
    assert result["n_answerable"] == 1 and result["n_unanswerable"] == 1
    # the offline lexical judge was used: the answer's claim is a subset of the passage's words
    assert result["judge"] == "lexical"
    assert result["faithfulness"] == 1.0
    # latency, tokens and cost are summarised; the fake provider is not free, so cost is n/a
    generation = result["generation"]
    assert generation["n"] == 2
    assert generation["latency_p50_ms"] == 12.0
    assert generation["mean_input_tokens"] == 100
    assert generation["total_cost_usd"] is None
    assert result["retrieval_p50_ms"] > 0


def test_eval_uses_an_llm_judge_when_given_one(index_dir):
    retriever = HybridRetriever.from_index_dir(index_dir, HashingEmbedder())
    questions = [
        {
            "id": "a1",
            "question": "What does LIME do?",
            "answerable": True,
            "gold": {"paper_id": "2001.00001v1", "page": 3, "evidence": "local linear surrogate"},
        }
    ]
    deps = {
        "provider": FakeProvider(router=routing),
        "judge": FakeProvider(router=routing),
        "titles": {},
    }
    result = evaluate(EvalConfig("t"), questions, retriever, True, deps)
    assert result["judge"] == "llm"


def test_eval_counts_provider_failures_instead_of_crashing(index_dir):
    class Flaky(FakeProvider):
        def complete(self, **kwargs):
            raise ProviderError("model not found")

    retriever = HybridRetriever.from_index_dir(index_dir, HashingEmbedder())
    questions = [{"id": "u1", "question": "Who won?", "answerable": False, "gold": None}]
    result = evaluate(
        EvalConfig("t"), questions, retriever, True, {"provider": Flaky(), "titles": {}}
    )
    assert result["errors"] == {"u1": "model not found"}
    assert result["generation"]["n"] == 0


def test_eval_retrieval_only_needs_no_provider(index_dir):
    retriever = HybridRetriever.from_index_dir(index_dir, HashingEmbedder())
    questions = [
        {
            "id": "a1",
            "question": "saliency maps pixels",
            "answerable": True,
            "gold": {"paper_id": "2001.00003v1", "page": 2, "evidence": "highlight the pixels"},
        }
    ]
    result = evaluate(EvalConfig("t", mode="bm25"), questions, retriever, False, {})
    assert result["hit@5"] == 1.0
    assert "refusal_accuracy" not in result
