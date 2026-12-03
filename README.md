# Research Paper Assistant (RAG)

Ask questions about 50 open-access arXiv papers on **explainable AI** (2017-2023) and get an answer
with **paper and page citations**. If the papers do not contain the answer, the assistant says
**"Not in the sources."** instead of guessing.

**Why it exists.** Searching dozens of papers for one fact is slow, and chatbots will happily make
up a plausible citation. This project is built around the opposite failure mode: every claim must
point at a page that was actually retrieved, citations are machine-checked, and quality is measured
rather than eyeballed.

**Success metric.** hit@5 >= 0.8 on a 20-question eval set, and unanswerable questions are refused.
The numbers below come from `python -m evals.run_eval`, not from impressions.

## Results

<!-- RESULTS:START -->
_Not run yet. Run `python -m evals.run_eval --generate --configs baseline,small-chunks --update-readme`
and this table is replaced with your measured results._
<!-- RESULTS:END -->

What the columns mean: **hit@5** = a relevant chunk is in the top 5; **MRR** = how near the top the
first relevant chunk is; **refusal acc** = answerable questions answered and unanswerable ones
refused; **cite paper / cite page** = the answer cited the gold paper / the gold page;
**faithfulness** = share of the answer's claims the cited passages support (LLM judge).
Each configuration changes one thing from `baseline`, so every difference has one cause.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Build time"]
        A[data/papers.csv<br/>50 arXiv papers] --> B[Download PDFs]
        B --> S[(PDF storage<br/>local or S3)]
        S --> C[PyMuPDF<br/>text per page]
        C --> D[Clean + chunk<br/>~500 tokens, 80 overlap<br/>paper + page metadata]
        D --> E[bge-small embeddings<br/>or Bedrock Titan]
        E --> F[(Chroma vectors<br/>or FAISS)]
        D --> G[(chunks.jsonl<br/>BM25 + display)]
    end
    subgraph Online["Per question"]
        Q[Question] --> H[Dense search]
        Q --> I[BM25 search]
        F --> H
        G --> I
        H --> J[Reciprocal rank fusion]
        I --> J
        J --> K[Top 5 chunks]
        K --> L[LLM provider<br/>Ollama / Anthropic / Bedrock<br/>structured output:<br/>answer + citations]
        L --> M[Citation check:<br/>cited page must be retrieved]
        M --> N[Answer or<br/>Not in the sources.]
    end
```

Details and design rationale: [docs/architecture.md](docs/architecture.md).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate        # Windows Git Bash: .venv/Scripts/activate
pip install -e ".[embed,dev,faiss]"                       # faiss is optional (second vector store)
cp .env.example .env

python -m paper_assistant fetch                           # download the 50 PDFs listed in data/papers.csv
python -m paper_assistant build-index                     # chunk, embed, index (slow on CPU, done once)

python -m paper_assistant ask "What metrics evaluate explanations?" --retrieval-only   # no LLM at all
```

### Answering: free and local by default

The default provider is **Ollama**, which runs an open model on your own machine. No account, no
API key, no per-token cost.

```bash
# install Ollama from https://ollama.com, then:
ollama pull llama3.2:3b
python -m paper_assistant ask "What metrics evaluate explanations?"

# paid alternatives, only if you want them (set the key / model in .env first):
python -m paper_assistant ask "..." --provider anthropic
python -m paper_assistant ask "..." --provider bedrock
```

| Provider | Cost | Set up | Structured output |
|---|---|---|---|
| `ollama` (default) | $0 | install Ollama, `ollama pull <model>` | JSON-schema constrained decoding |
| `anthropic` | per token | `pip install -e ".[anthropic]"`, `ANTHROPIC_API_KEY` | forced tool call |
| `bedrock` | per token | `pip install -e ".[bedrock]"`, AWS credentials, `BEDROCK_MODEL_ID` | Converse API forced tool choice |

All three return the same thing (answer, citations, token usage, latency) through one interface
(`providers/base.py`), so every check below applies to every provider: citations are verified
against the retrieved chunks, and an answer with no valid citation becomes "Not in the sources."
Small local models are less careful than frontier ones; the eval shows by how much.

If you were using Anthropic before this change, add `PROVIDER=anthropic` to `.env`.

### API and UI

```bash
uvicorn paper_assistant.api:app --port 8000               # API
streamlit run src/paper_assistant/ui.py                   # UI (talks to the API)
```

```bash
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How does LIME explain a prediction?", "k": 5}'
```

The response includes `provider`, `model`, `usage` (tokens), `retrieval_ms`, `generation_ms` and
`cost_usd` (`0.0` for local models; `null` until you set prices, see `.env.example`). The UI shows
the same numbers per question plus a session summary (latency p50/p95, tokens, cost).

### Documents: add, replace, remove without rebuilding

```bash
python -m paper_assistant add my-paper.pdf       # store + index one PDF (same id = replace)
python -m paper_assistant remove my-paper        # delete it from storage and the index
python -m paper_assistant sync                   # index new/changed files, drop vanished ones
python -m paper_assistant documents              # list what is indexed
```

Only new or changed documents are embedded: each document's fingerprint (a SHA-256 for local
files, the ETag on S3) is recorded in `documents.json`, and `sync` re-embeds a document only when
its fingerprint changes. `build-index` is still there for a full rebuild (or a new embedder).
`sync` refuses to delete the whole index when storage looks empty (wrong folder or bucket)
unless you pass `--allow-empty`.

The same operations are API endpoints. They are **disabled unless the server has `ADMIN_TOKEN`**
set, and every call must send it as `X-Admin-Token`:

```bash
export ADMIN_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
uvicorn paper_assistant.api:app --port 8000
curl -X POST localhost:8000/documents -H "X-Admin-Token: $ADMIN_TOKEN" -F file=@my-paper.pdf
curl -X DELETE localhost:8000/documents/my-paper -H "X-Admin-Token: $ADMIN_TOKEN"
curl localhost:8000/documents                    # listing is public and read-only
```

Uploads must start with `%PDF-`, are limited to 25 MB (`MAX_UPLOAD_MB`), and must contain
extractable text (scanned PDFs are rejected: there is no OCR). Uploaded documents are cited by
their id and have no arXiv link.

### Vector store and PDF storage

- **Vector store.** Chroma is the default. FAISS is a separate, optional backend
  (`VECTOR_STORE=faiss`); it is not a replacement. `python -m paper_assistant convert-vectors
  --to faiss` copies the existing vectors without re-embedding. A copy is a snapshot: after
  adding or removing documents, change the vectors in the store you use (the app reports a
  mismatch instead of searching stale data).
- **PDF storage.** `STORAGE_BACKEND=local` (default, `data/pdfs`) or `s3` (`S3_BUCKET`,
  `S3_PREFIX`). Embeddings can also come from Amazon Bedrock (`build-index --embedder bedrock`).
  `infra/template.yaml` is an optional CloudFormation template for the bucket and IAM policy;
  see [docs/DEPLOY.md](docs/DEPLOY.md).

## Evaluate

```bash
python -m evals.run_eval                                  # retrieval only: free, no LLM
python -m evals.run_eval --generate --providers ollama    # + refusal, citations, faithfulness, latency, cost
python -m evals.run_eval --generate --providers ollama,anthropic --update-benchmark
python -m evals.run_eval --compare-stores --update-benchmark          # Chroma vs FAISS
python -m evals.run_eval --configs baseline,small-chunks --update-readme
```

Available configurations: `baseline`, `small-chunks`, `large-chunks`, `dense-only`, `bm25-only`,
`no-references`. The eval set is `evals/dataset.jsonl`: 20 answerable questions (each tied to a
verbatim evidence phrase on a known page) and 6 unanswerable ones, including one near-miss where
the corpus discusses the EU AI Act but never mentions penalties.

The model comparison (accuracy, latency, tokens, cost) and its caveats are in
[docs/BENCHMARK.md](docs/BENCHMARK.md). The tables there are written by the command above and
say "Not run yet" until you run it. The default faithfulness judge is an offline word-overlap
proxy (free); use `--judge llm --judge-provider anthropic` for a stronger one.

## Tests

```bash
pytest          # no network, no model download, no API key, no AWS account
ruff check .
```

Tests use a deterministic fake embedder and a fake LLM provider; Ollama is tested against a mocked
HTTP server, Bedrock against a fake client, and S3 against `moto`. CI runs in seconds. None of
that proves a real model, Bedrock or S3 works: see "What has not been verified" below.

## Deploy

`docker compose up --build` starts the app with a local Ollama server and needs no paid API key.
Docker image details, Hugging Face Spaces and the AWS template: [docs/DEPLOY.md](docs/DEPLOY.md).

## Limitations

- **Tables lose their structure.** PDF extraction reads a table cell by cell, so table-heavy
  questions retrieve poorly. Not fixed here; a layout-aware parser would be the next step.
- **Small, single-author eval set.** 26 questions written by one person. Questions share many words
  with their evidence, which flatters keyword search; add paraphrase-heavy questions before trusting
  small differences between configurations.
- **Refusal relies on the LLM.** Fused RRF scores are not calibrated probabilities, so there is no
  retrieval-score threshold. The citation check and the eval's refusal metric are the safety nets.
- **Corpus is fixed and old** (2017-2023, mostly preprints). No LLM-era XAI work.
- **A chunk never crosses a page**, so a sentence that spans a page break is split.
- **The judges can be wrong.** Faithfulness is an estimate. The default offline judge is a
  word-overlap proxy that cannot see negation or paraphrase; the LLM judge has its own error
  rate. Spot-check a few verdicts by hand.
- **Small local models refuse less reliably** and may follow the citation format less well. The
  citation check still protects the output, but expect lower answer rates than frontier models.
- **Documents sync, they do not version.** Replacing a document replaces its chunks; there is no
  history in the index (S3 bucket versioning keeps old PDFs).
- **Scanned PDFs are not supported** (no OCR), and neither is multi-user access control: the
  admin token is a single shared secret.

## What has not been verified

Written and tested with fakes and mocks, but not run against the real service: a real Ollama
model, Anthropic, Bedrock (generation and embeddings), a real S3 bucket, the CloudFormation
template in an AWS account (it passes `cfn-lint`), and the Docker image build. The first run of
each is where surprises show up; the error messages say what to fix.

## Layout

```
src/paper_assistant/   ingest, embedders, index, retrieve, generate, judge, pipeline, api, ui, cli
  providers/           LLM interface + anthropic, ollama, bedrock
  storage/             PDF storage: local, s3
  vectorstores/        chroma (default), faiss (optional)
evals/                 dataset.jsonl, run_eval.py, metrics.py, results/
infra/template.yaml    optional AWS resources (S3 bucket, IAM policy)
docker-compose.yml     app + Ollama, no paid API
docs/                  architecture, deploy, benchmark
tests/                 pytest suite
data/papers.csv        the 50 papers (PDFs and the index are rebuilt, not committed)
```
