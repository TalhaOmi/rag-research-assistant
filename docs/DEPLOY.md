# Deploying

Nothing here needs a paid API. Paid providers and AWS are optional add-ons.

## Docker Compose (free, local)

```bash
docker compose up --build
```

Open http://localhost:7860. Three services start in order:

1. `ollama`: the model server.
2. `ollama-pull`: a one-off job that downloads the model (`OLLAMA_MODEL`, default `llama3.2:3b`,
   about 2 GB, once; it is kept in a volume).
3. `app`: the API and UI, with `PROVIDER=ollama`.

The first build downloads the 50 PDFs and the embedding model into the image (needs access to
arxiv.org and huggingface.co; arXiv asks for a pause between downloads, so it takes a few
minutes). Uploaded PDFs and the index live in the `app-data` volume. After rebuilding the image
with a different corpus, run `docker compose down -v` once to refresh the volume.

To enable uploads in the UI, give the app a long random token:

```bash
ADMIN_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))") docker compose up
```

Without `ADMIN_TOKEN` the upload, delete and sync endpoints are disabled. Compose runs Ollama on
the CPU; a CPU-only 3B model answers in seconds to tens of seconds. For a GPU, see Ollama's
Docker documentation and add the GPU settings to the `ollama` service.

## Docker image alone

```bash
docker build -t paper-assistant .                         # no API key needed
docker run -p 7860:7860 -e OLLAMA_HOST=http://host.docker.internal:11434 paper-assistant
```

This uses an Ollama server you already run on the host. To use a paid provider instead, include
its extra at build time and pass its settings at run time (keys are never baked into the image):

```bash
docker build --build-arg EXTRAS=embed,anthropic -t paper-assistant .
docker run -p 7860:7860 -e PROVIDER=anthropic -e ANTHROPIC_API_KEY=sk-ant-... paper-assistant
```

## Hugging Face Spaces (public demo)

A Space has no Ollama server next to it, so it needs a hosted provider (or a separate Ollama
host you reach over the network via `OLLAMA_HOST`).

1. Create a new Space: **SDK = Docker**, hardware = CPU basic.
2. Build with the provider's extra: in the Space's **Settings -> Variables**, set the build
   argument `EXTRAS` to `embed,anthropic` (or change the default in the `Dockerfile` of the
   Space repo).
3. Add the Space as a git remote and push this repo to it:
   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/<space-name>
   git push space main
   ```
4. Hugging Face needs this block at the very top of `README.md` **in the Space repo**. Add it in
   a commit you push only to the Space, so your GitHub README stays clean:
   ```yaml
   ---
   title: Research Paper Assistant
   emoji: 📄
   sdk: docker
   app_port: 7860
   ---
   ```
5. In the Space: **Settings -> Variables and secrets**: variable `PROVIDER=anthropic`, secret
   `ANTHROPIC_API_KEY`. Do not set `ADMIN_TOKEN` on a public demo unless you want uploads.
6. **Set a monthly spend cap on that API key in the Anthropic console first.** The Space is public.
7. Wait for the build to finish, then ask a question and a deliberately unanswerable one.

## AWS (optional): S3 storage and Bedrock

Only if you want the PDFs in S3 and/or Bedrock for generation or embeddings.

```bash
aws cloudformation deploy \
  --template-file infra/template.yaml --stack-name paper-assistant \
  --capabilities CAPABILITY_IAM \
  --parameter-overrides BucketName=<globally-unique-name> \
      BedrockModelArns=<model-arn>,<embedding-model-arn> \
      AttachToRoleName=<your-app-role>        # optional
```

It creates a private bucket (all public access blocked, encryption on, versioning on, HTTPS
only; it is retained if you delete the stack) and a managed policy limited to listing and
reading/writing/deleting under one prefix and invoking the Bedrock models you list. It creates no
users and no access keys. Credentials come from the usual AWS chain; on AWS give the app an IAM
role rather than keys. Then set:

```bash
STORAGE_BACKEND=s3  S3_BUCKET=<name>  S3_PREFIX=papers/
PROVIDER=bedrock    BEDROCK_MODEL_ID=<model id>       # and AWS_REGION
python -m paper_assistant sync                        # index what is in the bucket
python -m paper_assistant build-index --embedder bedrock   # only to switch embeddings (rebuilds)
```

A model must be enabled for your account and region, and it must support Converse tool use with a
forced tool choice. Check the Bedrock model access page. Costs and quotas are yours to review
first; this repo does not estimate AWS bills. Run `aws cloudformation validate-template` /
`cfn-lint infra/template.yaml` after editing the template.

Switching storage backends changes document fingerprints (SHA-256 locally, ETag on S3), so the
first `sync` after a switch re-embeds everything once.

## Cost control

- The default provider is free. For paid ones: set a spend cap on the key, and use a small model.
- Put the provider's per-million-token prices in `.env` to see cost per question and per eval
  run; without them cost shows `n/a` instead of a guess.
- The eval caches every LLM call under `.cache/llm`, so re-running is free (and latency is
  replayed from the first run; use `--no-cache` to re-measure).
- Each question sends 5 chunks (about 2k tokens).
- Bedrock embeddings are billed per input token: use `sync` (embeds only what changed), and avoid
  `build-index --embedder bedrock` on a large corpus without checking the price.
