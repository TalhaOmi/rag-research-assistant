"""Faithfulness: is every claim in the answer supported by the passages it cites?

Two judges, same interface:

* LLM judge (`provider` given): splits the answer into factual claims and has a model check each
  against the cited chunks. Accurate, but it costs tokens (and, with a paid provider, money).
* Lexical judge (`provider=None`): fully offline and free. It splits the answer into sentences
  and calls a sentence supported when most of its content words (numbers included) appear in
  the cited passages. It rewards copying and cannot see negation or paraphrase, so treat its
  scores as a cheap, repeatable proxy for comparing runs, never as an absolute truth. Reports
  label which judge produced a number.

Faithfulness = supported claims / total claims. This catches the dangerous failure of RAG: a
fluent answer with a real-looking citation that does not actually say what the answer says.
Spot-check a few verdicts by hand whichever judge you use.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from paper_assistant.generate import REFUSAL, Answer
from paper_assistant.providers.base import LLMProvider, Usage
from paper_assistant.retrieve_text import tokenize

JUDGE_SYSTEM = """You are a strict fact-checker. You receive an ANSWER and the SOURCE passages \
it cites. Split the answer into its individual factual claims. For each claim decide whether the \
SOURCE passages directly support it. A claim that is plausible or true in general but not stated \
or clearly implied by the passages is NOT supported. Ignore citation markers when listing claims."""

JUDGE_TOOL = {
    "name": "submit_verdict",
    "description": "Report whether each claim in the answer is supported by the sources.",
    "input_schema": {
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim": {"type": "string"},
                        "supported": {"type": "boolean"},
                    },
                    "required": ["claim", "supported"],
                },
            }
        },
        "required": ["claims"],
    },
}

LEXICAL_THRESHOLD = 0.6  # share of a sentence's content words that must appear in the sources
_STOPWORDS = frozenset(
    "the a an and or but of to in on for with by from as at is are was were be been being it its "
    "this that these those which who whom what when where how not no than then also can could may "
    "might will would should has have had do does did into over under between about such their "
    "there they them he she we our you your more most other some any each both".split()
)
_CITATION = re.compile(r"\[[^\]]*\]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Verdict:
    faithfulness: float  # supported / total, 1.0 when there are no claims
    claims: list[dict]
    method: str = "llm"  # "llm" or "lexical"
    usage: Usage = field(default_factory=Usage)


def cited_passages(answer: Answer) -> list[str]:
    cited = {(c.paper_id, c.page) for c in answer.citations}
    return [
        f"[{h.chunk.paper_id}, p.{h.chunk.page}] {h.chunk.text}"
        for h in answer.hits
        if (h.chunk.paper_id, h.chunk.page) in cited
    ]


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _content_words(text: str) -> set[str]:
    return {_stem(w) for w in tokenize(text) if w not in _STOPWORDS}


def lexical_faithfulness(answer: Answer, threshold: float = LEXICAL_THRESHOLD) -> Verdict:
    """Offline judge: see the module docstring for what this can and cannot detect."""
    if answer.answer.strip() == REFUSAL:
        return Verdict(1.0, [], method="lexical")  # refusing makes no claims
    sources: set[str] = set()
    for passage in cited_passages(answer):
        sources |= _content_words(passage)

    claims = []
    for sentence in _SENTENCE_END.split(_CITATION.sub(" ", answer.answer)):
        words = _content_words(sentence)
        if len(words) < 3:  # too short to be a checkable claim
            continue
        overlap = len(words & sources) / len(words)
        claims.append(
            {"claim": sentence.strip(), "supported": overlap >= threshold, "overlap": overlap}
        )
    if not claims:
        return Verdict(1.0, [], method="lexical")
    supported = sum(1 for c in claims if c["supported"])
    return Verdict(supported / len(claims), claims, method="lexical")


def judge_faithfulness(answer: Answer, provider: LLMProvider | None = None) -> Verdict:
    """Score the answer. With a provider this uses an LLM judge; without one, the offline judge."""
    if provider is None:
        return lexical_faithfulness(answer)

    passages = cited_passages(answer)
    user = (
        "SOURCES:\n\n" + "\n\n".join(passages) + f"\n\nANSWER:\n{answer.answer}"
        if passages
        else f"SOURCES: (none)\n\nANSWER:\n{answer.answer}"
    )
    completion = provider.complete(system=JUDGE_SYSTEM, user=user, tool=JUDGE_TOOL)
    raw = completion.payload.get("claims", [])
    claims = (
        [c for c in raw if isinstance(c, dict) and "supported" in c]
        if isinstance(raw, list)
        else []
    )
    if not claims:
        return Verdict(1.0, [], method="llm", usage=completion.usage)
    supported = sum(1 for c in claims if c["supported"] is True)
    return Verdict(supported / len(claims), claims, method="llm", usage=completion.usage)
