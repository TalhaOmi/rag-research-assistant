"""Evaluate retrieval and (optionally) generation quality on evals/dataset.jsonl.

    python -m evals.run_eval                                        # retrieval only: free, no LLM
    python -m evals.run_eval --generate --providers ollama          # + refusal, citations, faith.
    python -m evals.run_eval --generate --providers ollama,anthropic --update-benchmark
    python -m evals.run_eval --generate --providers ollama --judge llm --judge-provider anthropic
    python -m evals.run_eval --compare-stores --update-benchmark    # Chroma vs FAISS retrieval
    python -m evals.run_eval --configs baseline,small-chunks --update-readme

Each configuration changes ONE thing relative to `baseline`, so any difference in the table has
exactly one cause. Results are written to evals/results/ as JSON plus a Markdown table
(latest.md). `--update-readme` writes the table into README.md; `--update-benchmark` writes the
model and vector-store comparisons into docs/BENCHMARK.md.

Metrics
    hit@5      was a relevant chunk in the top 5? (relevant = right paper + evidence phrase)
    MRR        mean of 1/rank of the first relevant chunk (0 if not retrieved in the top 10)
    refusal    answerable questions answered AND unanswerable questions refused
    cite_paper/cite_page   did the answer cite the gold paper / the gold page?
    faith      share of the answer's claims that the cited passages support (judge: see --judge)
    latency    retrieval and generation time per question (p50 / p95)
    cost       USD from token counts x prices YOU configure (see pricing.py); 0 for local models

Latency of a cached (replayed) LLM call is the latency measured when it was first made; the
report says how many calls were replayed. Delete .cache/llm to re-measure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from evals.metrics import first_relevant_rank, hit_at_k, mean, reciprocal_rank
from paper_assistant import config
from paper_assistant.embedders import EMBEDDERS, get_embedder
from paper_assistant.generate import REFUSAL, answer_question
from paper_assistant.index import (
    IndexManager,
    build_index,
    convert_vectors,
    load_chunks,
    load_meta,
)
from paper_assistant.ingest import build_chunks, load_titles
from paper_assistant.judge import judge_faithfulness
from paper_assistant.llm import DiskCache, get_provider
from paper_assistant.perf import format_cost, format_ms, percentile, summarise
from paper_assistant.pricing import cost_usd
from paper_assistant.providers.base import ProviderError
from paper_assistant.retrieve import HybridRetriever
from paper_assistant.storage import LocalStorage
from paper_assistant.vectorstores import STORES, open_vector_store

EVAL_DIR = Path(__file__).resolve().parent
DATASET = EVAL_DIR / "dataset.jsonl"
RESULTS_DIR = EVAL_DIR / "results"
README = EVAL_DIR.parent / "README.md"
BENCHMARK = EVAL_DIR.parent / "docs" / "BENCHMARK.md"
RESULTS_START = "<!-- RESULTS:START -->"
RESULTS_END = "<!-- RESULTS:END -->"
MODELS_MARKERS = ("<!-- MODELS:START -->", "<!-- MODELS:END -->")
STORES_MARKERS = ("<!-- STORES:START -->", "<!-- STORES:END -->")
TOP_K = 5
MRR_DEPTH = 10


@dataclass(frozen=True)
class EvalConfig:
    name: str
    chunk_tokens: int = config.CHUNK_TOKENS
    overlap_tokens: int = config.OVERLAP_TOKENS
    mode: str = "hybrid"
    drop_references: bool = False


CONFIGS = {
    c.name: c
    for c in [
        EvalConfig("baseline"),
        EvalConfig("small-chunks", chunk_tokens=250, overlap_tokens=40),
        EvalConfig("large-chunks", chunk_tokens=800, overlap_tokens=120),
        EvalConfig("dense-only", mode="dense"),
        EvalConfig("bm25-only", mode="bm25"),
        EvalConfig("no-references", drop_references=True),
    ]
}


def load_dataset(path: Path = DATASET) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _corpus_fingerprint(storage: LocalStorage) -> str:
    docs = storage.list_documents()
    return hashlib.sha1(repr([(d.doc_id, d.fingerprint) for d in docs]).encode()).hexdigest()


def _reusable_default_index(cfg: EvalConfig, embedder_name: str, storage: LocalStorage) -> bool:
    """Can the index the app already uses stand in for this config? Only if it was built with
    exactly these settings from exactly the documents now in storage."""
    meta = load_meta(config.INDEX_DIR)
    if not meta or meta.get("embedder") != embedder_name:
        return False
    same_settings = (
        meta.get("chunk_tokens") == cfg.chunk_tokens
        and meta.get("overlap_tokens") == cfg.overlap_tokens
        and bool(meta.get("drop_references", False)) == cfg.drop_references
    )
    if not same_settings:
        return False
    registry = IndexManager(config.INDEX_DIR, _NameOnly(embedder_name)).registry()
    return set(registry) == {d.doc_id for d in storage.list_documents()}


class _NameOnly:
    """Stands in for an embedder where only its name is needed (never asked to embed)."""

    def __init__(self, name: str):
        self.name = name


def _ensure_store(index_dir: Path, vector_store: str, label: str) -> None:
    """Make sure `vector_store` holds exactly this index's vectors (copying them from Chroma
    without re-embedding if it is missing or stale)."""
    if vector_store == "chroma":
        return
    if open_vector_store(index_dir, vector_store).count() != len(load_chunks(index_dir)):
        print(f"  [{label}] copying vectors to {vector_store} (no re-embedding)")
        convert_vectors(index_dir, "chroma", vector_store)


def index_for(
    cfg: EvalConfig, embedder_name: str, cache: dict, vector_store: str = "chroma"
) -> HybridRetriever:
    """Build (or reuse) one index per distinct chunking setup. Modes share an index.

    Reuse order: the app's own index if its settings match (no embedding at all), then an index
    cached from an earlier eval run, else build one (minutes on CPU: embedding is the slow step).
    """
    storage = LocalStorage(config.PDF_DIR)
    key = (cfg.chunk_tokens, cfg.overlap_tokens, cfg.drop_references, embedder_name, vector_store)
    if key in cache:
        return cache[key]

    embedder = get_embedder(embedder_name)
    if _reusable_default_index(cfg, embedder_name, storage):
        index_dir = config.INDEX_DIR
        print(f"  [{cfg.name}] reusing the app index at {index_dir}")
    else:
        digest = hashlib.sha1(repr((*key[:4], _corpus_fingerprint(storage))).encode())
        index_dir = config.CACHE_DIR / "eval-indexes" / digest.hexdigest()[:10]
        if (index_dir / "meta.json").exists() and load_meta(index_dir).get("n_chunks"):
            print(f"  [{cfg.name}] reusing cached eval index {index_dir.name}")
        else:
            chunks = build_chunks(
                chunk_tokens=cfg.chunk_tokens,
                overlap_tokens=cfg.overlap_tokens,
                drop_references=cfg.drop_references,
            )
            print(f"  [{cfg.name}] building index: {len(chunks)} chunks -> {index_dir.name}")
            build_index(
                chunks,
                embedder,
                index_dir,
                meta={
                    "chunk_tokens": cfg.chunk_tokens,
                    "overlap_tokens": cfg.overlap_tokens,
                    "drop_references": cfg.drop_references,
                },
            )
    _ensure_store(index_dir, vector_store, cfg.name)
    cache[key] = HybridRetriever.from_index_dir(index_dir, embedder, vector_store)
    return cache[key]


def evaluate(cfg: EvalConfig, questions: list[dict], retriever, generate: bool, deps: dict) -> dict:
    """Score one configuration. With `generate`, `deps` holds: provider (LLMProvider), judge
    (LLMProvider or None for the offline lexical judge) and titles."""
    ranks, hit5, rr, retrieval_ms = [], [], [], []
    refusal_ok, cite_paper, cite_page, faith = [], [], [], []
    calls, errors, rows, cached_calls = [], {}, [], 0
    judge_method = "lexical"

    for q in questions:
        started = time.perf_counter()
        hits = retriever.search(q["question"], k=MRR_DEPTH, mode=cfg.mode)
        retrieval_ms.append((time.perf_counter() - started) * 1000)
        row = {"id": q["id"], "answerable": q["answerable"]}

        if q["answerable"]:
            rank = first_relevant_rank([h.chunk for h in hits], q["gold"])
            ranks.append(rank)
            hit5.append(1.0 if hit_at_k(rank, TOP_K) else 0.0)
            rr.append(reciprocal_rank(rank))
            row["rank"] = rank

        if generate:
            try:
                answer = answer_question(
                    q["question"], hits[:TOP_K], deps["provider"], titles=deps["titles"]
                )
            except ProviderError as error:
                errors[q["id"]] = str(error)  # excluded from generation metrics, reported
                row["error"] = str(error)
                rows.append(row)
                continue
            if hits:
                calls.append(
                    {
                        "latency_ms": answer.latency_ms,
                        "input_tokens": answer.usage.input_tokens,
                        "output_tokens": answer.usage.output_tokens,
                        "cost_usd": cost_usd(answer.provider, answer.usage),
                    }
                )
                cached_calls += int(answer.cached)
            refused = (not answer.answerable) or answer.answer == REFUSAL
            refusal_ok.append(1.0 if refused != q["answerable"] else 0.0)
            row["refused"] = refused
            if q["answerable"] and not refused:
                gold = q["gold"]
                cite_paper.append(
                    1.0 if any(c.paper_id == gold["paper_id"] for c in answer.citations) else 0.0
                )
                cite_page.append(
                    1.0
                    if any(
                        c.paper_id == gold["paper_id"] and c.page == gold["page"]
                        for c in answer.citations
                    )
                    else 0.0
                )
                verdict = judge_faithfulness(answer, deps.get("judge"))
                judge_method = verdict.method
                faith.append(verdict.faithfulness)
                row["faithfulness"] = verdict.faithfulness
            elif q["answerable"]:
                cite_paper.append(0.0)
                cite_page.append(0.0)
        rows.append(row)

    result = {
        "config": asdict(cfg),
        "n_answerable": sum(1 for q in questions if q["answerable"]),
        "n_unanswerable": sum(1 for q in questions if not q["answerable"]),
        "hit@5": mean(hit5),
        "mrr": mean(rr),
        "retrieval_p50_ms": percentile(retrieval_ms, 50),
        "retrieval_p95_ms": percentile(retrieval_ms, 95),
        "rows": rows,
    }
    if generate:
        provider = deps["provider"]
        result.update(
            {
                "provider": provider.name,
                "model": provider.model,
                "judge": judge_method,
                "refusal_accuracy": mean(refusal_ok),
                "citation_paper": mean(cite_paper),
                "citation_page": mean(cite_page),
                "faithfulness": mean(faith),
                "generation": summarise(calls),
                "cached_calls": cached_calls,
                "errors": errors,
            }
        )
    return result


def describe(cfg: EvalConfig) -> str:
    bits = [f"{cfg.chunk_tokens}/{cfg.overlap_tokens} tok", cfg.mode]
    if cfg.drop_references:
        bits.append("no refs")
    return ", ".join(bits)


def _ms(value: float | None) -> str:
    return format_ms(value)


def to_markdown(results: list[dict], embedder: str, generate: bool) -> str:
    """Table for the README (one row per configuration x provider)."""
    head = ["Config", "Setup", "hit@5", "MRR", "retrieval p50"]
    if generate:
        head = ["Config", "Model", *head[2:]] + [
            "refusal acc", "cite paper", "cite page", "faithfulness",
            "gen p50", "gen p95", "tokens in/out", "cost",
        ]  # fmt: skip
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in results:
        cfg = EvalConfig(**r["config"])
        cells = [cfg.name]
        cells.append(f"{r['provider']} / {r['model']}" if generate else describe(cfg))
        cells += [f"{r['hit@5']:.2f}", f"{r['mrr']:.2f}", _ms(r["retrieval_p50_ms"])]
        if generate:
            g = r["generation"]
            tokens = (
                "n/a"
                if g["mean_input_tokens"] is None
                else f"{g['mean_input_tokens']:.0f} / {g['mean_output_tokens']:.0f}"
            )
            cells += [
                f"{r['refusal_accuracy']:.2f}",
                f"{r['citation_paper']:.2f}",
                f"{r['citation_page']:.2f}",
                f"{r['faithfulness']:.2f} ({r['judge']})",
                _ms(g["latency_p50_ms"]),
                _ms(g["latency_p95_ms"]),
                tokens,
                format_cost(g["total_cost_usd"]),
            ]
        lines.append("| " + " | ".join(cells) + " |")
    n_a, n_u = results[0]["n_answerable"], results[0]["n_unanswerable"]
    lines.append(f"\n{n_a} answerable + {n_u} unanswerable questions; embedder: `{embedder}`.")
    if generate:
        cached = sum(r["cached_calls"] for r in results)
        if cached:
            lines.append(
                f"{cached} LLM calls were replayed from the cache, so their latency is from "
                "the original run."
            )
        for r in results:
            if r["errors"]:
                lines.append(
                    f"{r['provider']} / {r['model']}: {len(r['errors'])} question(s) failed "
                    "and are excluded from its generation metrics."
                )
    return "\n".join(lines)


def stores_markdown(results: list[dict]) -> str:
    """Chroma vs FAISS: same questions, same vectors, so quality should match; latency differs."""
    lines = [
        "| Vector store | hit@5 | MRR | retrieval p50 | retrieval p95 |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['vector_store']} | {r['hit@5']:.2f} | {r['mrr']:.2f} | "
            f"{_ms(r['retrieval_p50_ms'])} | {_ms(r['retrieval_p95_ms'])} |"
        )
    return "\n".join(lines)


def replace_block(text: str, start: str, end: str, body: str) -> str:
    """Swap whatever sits between two marker lines for `body`."""
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
    if not pattern.search(text):
        raise ValueError(f"file has no {start} / {end} markers")
    return pattern.sub(lambda _: f"{start}\n{body}\n{end}", text)


def replace_results_block(readme_text: str, table: str) -> str:
    try:
        return replace_block(readme_text, RESULTS_START, RESULTS_END, table)
    except ValueError as error:
        raise ValueError("README has no RESULTS:START / RESULTS:END markers") from error


def run_stamp() -> str:
    return time.strftime("%Y-%m-%d")


def save(results: list[dict], name: str, table: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (RESULTS_DIR / f"{stamp}-{name}.json").write_text(json.dumps(results, indent=2), "utf-8")
    (RESULTS_DIR / "latest.md").write_text(table + "\n", encoding="utf-8")
    print(f"\nSaved to {RESULTS_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default="baseline")
    parser.add_argument("--embedder", choices=EMBEDDERS, default="st")
    parser.add_argument("--generate", action="store_true", help="also run the LLM(s) and judge")
    parser.add_argument(
        "--providers", default=config.PROVIDER, help="comma list: ollama,anthropic,bedrock"
    )
    parser.add_argument("--judge", choices=["lexical", "llm"], default="lexical")
    parser.add_argument("--judge-provider", default=None, help="provider for --judge llm")
    parser.add_argument("--vector-store", choices=STORES, default="chroma")
    parser.add_argument("--compare-stores", action="store_true", help="chroma vs faiss, retrieval")
    parser.add_argument("--no-cache", action="store_true", help="do not replay cached LLM calls")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--update-readme", action="store_true", help="write table into README.md")
    parser.add_argument(
        "--update-benchmark", action="store_true", help="write comparison into docs/BENCHMARK.md"
    )
    args = parser.parse_args()
    if args.update_benchmark and not (args.generate or args.compare_stores):
        parser.error("--update-benchmark needs --generate or --compare-stores")

    questions = load_dataset(args.dataset)
    index_cache: dict = {}

    if args.compare_stores:
        cfg = CONFIGS["baseline"]
        rows = []
        for store in STORES:
            print(f"Evaluating retrieval with {store}")
            retriever = index_for(cfg, args.embedder, index_cache, store)
            rows.append({**evaluate(cfg, questions, retriever, False, {}), "vector_store": store})
        table = stores_markdown(rows)
        print("\n" + table)
        save(rows, f"{args.embedder}-stores", table)
        if args.update_benchmark:
            header = f"_Run {run_stamp()}, embedder `{args.embedder}`, baseline config._\n\n"
            text = BENCHMARK.read_text(encoding="utf-8")
            BENCHMARK.write_text(
                replace_block(text, *STORES_MARKERS, header + table), encoding="utf-8"
            )
            print(f"Updated {BENCHMARK.name}")
        if not args.generate:
            return

    chosen = [CONFIGS[name.strip()] for name in args.configs.split(",")]
    cache = None if args.no_cache else DiskCache()
    providers = [p.strip() for p in args.providers.split(",")] if args.generate else [None]
    judge = (
        get_provider(args.judge_provider, cache=cache)
        if args.generate and args.judge == "llm"
        else None
    )
    titles = load_titles() if args.generate else {}

    results = []
    for cfg in chosen:
        retriever = index_for(cfg, args.embedder, index_cache, args.vector_store)
        for name in providers:
            label = f"{cfg.name}" + (f" with {name}" if name else "")
            print(f"Evaluating {label} ({describe(cfg)})")
            deps = {}
            if name:
                deps = {
                    "provider": get_provider(name, cache=cache),
                    "judge": judge,
                    "titles": titles,
                }
            results.append(evaluate(cfg, questions, retriever, args.generate, deps))

    table = to_markdown(results, args.embedder, args.generate)
    print("\n" + table)
    save(results, f"{args.embedder}-{'generate' if args.generate else 'retrieval'}", table)

    if args.update_readme:
        README.write_text(
            replace_results_block(README.read_text(encoding="utf-8"), table), encoding="utf-8"
        )
        print(f"Updated {README.name}")
    if args.update_benchmark and args.generate:
        header = (
            f"_Run {run_stamp()}, embedder `{args.embedder}`, vector store "
            f"`{args.vector_store}`, judge `{args.judge}`. Costs use the prices set in the "
            "environment; `n/a` means none were set._\n\n"
        )
        text = BENCHMARK.read_text(encoding="utf-8")
        BENCHMARK.write_text(replace_block(text, *MODELS_MARKERS, header + table), "utf-8")
        print(f"Updated {BENCHMARK.name}")


if __name__ == "__main__":
    main()
