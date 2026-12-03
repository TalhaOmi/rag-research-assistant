# Benchmark: models, cost and vector stores

This page compares answer **quality, latency and cost** across LLM providers on the same 26
questions and the same retrieved passages, and compares the **vector stores** (Chroma and FAISS)
on retrieval quality and speed. Nothing on this page is typed in by hand: the tables are written
by `evals/run_eval.py`, and until you run it they say so.

## How to reproduce

```bash
# 1. models: same retrieval, different generators (run only the providers you have set up)
python -m evals.run_eval --generate --providers ollama,anthropic,bedrock --update-benchmark

# 2. vector stores: same vectors in Chroma and in FAISS (copied, not re-embedded)
pip install -e ".[faiss]"
python -m evals.run_eval --compare-stores --update-benchmark
```

Useful options: `--judge llm --judge-provider anthropic` (stronger faithfulness judge, costs
tokens), `--no-cache` (re-measure latency instead of replaying cached calls),
`--embedder st|bedrock`. Prices for the cost column come from the environment
(`ANTHROPIC_INPUT_PRICE_PER_MTOK`, ... see `.env.example`); if they are not set the column says
`n/a` rather than guessing.

## What each column means

| Column | Meaning |
|---|---|
| hit@5, MRR | Retrieval quality. Identical for every model, because retrieval does not depend on the LLM. |
| refusal acc | Answerable questions answered **and** unanswerable questions refused. |
| cite paper / cite page | The answer cited the gold paper / the gold page (only counted when it answered). |
| faithfulness | Share of the answer's claims the cited passages support. The judge used is shown in brackets: `lexical` (offline word-overlap proxy, free) or `llm`. |
| gen p50 / p95 | Median and 95th-percentile LLM call time per question. |
| tokens in/out | Mean prompt and completion tokens per question. |
| cost | Total USD for the run: tokens x the prices you configured. `$0 (local)` for Ollama. Generation only; judge tokens are not included. |

## How to read it honestly

- **26 questions is small.** A difference of one or two questions is noise. Treat gaps under
  about 0.1 as ties.
- **Lexical faithfulness is a proxy.** It rewards copying from the passage and cannot see
  negation or paraphrase. Use it to compare runs cheaply; confirm with `--judge llm` and by
  reading a few answers.
- **Latency depends on the hardware.** The local model's speed is that of the machine it ran on
  (CPU or GPU). Cloud latency includes the network. The report states when calls were replayed
  from the cache; those carry the original run's timing.
- **Refusal accuracy is the number to watch for small local models.** They tend to answer
  from memory instead of saying "Not in the sources."

## Models

<!-- MODELS:START -->
_Not run yet. Run `python -m evals.run_eval --generate --providers ollama --update-benchmark`
(add `anthropic` and `bedrock` once configured) and this table is replaced with your measured
results._
<!-- MODELS:END -->

## Vector stores

Chroma is the default store (a database: persistence, metadata, approximate HNSW search). FAISS
is an optional library (exact flat search, no database). Both receive the same vectors, so
quality should match; the interesting difference is retrieval time.

<!-- STORES:START -->
_Not run yet. Run `python -m evals.run_eval --compare-stores --update-benchmark`._
<!-- STORES:END -->
