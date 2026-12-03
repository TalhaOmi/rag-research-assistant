"""Command line entry points:

python -m paper_assistant fetch                      download the PDFs listed in data/papers.csv
python -m paper_assistant build-index                rebuild the whole index from storage
python -m paper_assistant sync                       embed only new/changed documents, drop removed
python -m paper_assistant documents                  list indexed documents
python -m paper_assistant add file.pdf [--id ID]     store + index one PDF (replaces same id)
python -m paper_assistant remove ID                  delete one document everywhere
python -m paper_assistant convert-vectors --to faiss copy vectors to another backend, no re-embed
python -m paper_assistant ask "question" [--provider ollama|anthropic|bedrock] [--retrieval-only]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from paper_assistant import config
from paper_assistant.embedders import EMBEDDERS
from paper_assistant.vectorstores import STORES


def _cmd_fetch(args: argparse.Namespace) -> int:
    from paper_assistant.corpus import fetch_corpus

    failed = fetch_corpus()
    if failed:
        print("Failed (re-run to retry):", ", ".join(failed))
        return 1
    print("All PDFs present.")
    return 0


def _cmd_build_index(args: argparse.Namespace) -> int:
    from paper_assistant.embedders import get_embedder
    from paper_assistant.index import META_FILE, IndexManager
    from paper_assistant.storage import get_storage

    storage = get_storage()
    if not storage.list_documents():
        print(
            f"No PDFs found in storage ({config.STORAGE_BACKEND}). "
            "Run: python -m paper_assistant fetch"
        )
        return 1
    (config.INDEX_DIR / META_FILE).unlink(missing_ok=True)  # a rebuild may change the embedder
    manager = IndexManager(
        config.INDEX_DIR,
        get_embedder(args.embedder),
        vector_store=args.vector_store,
        chunk_tokens=args.chunk_tokens,
        overlap_tokens=args.overlap_tokens,
        drop_references=args.drop_references,
    )
    manager.reset()
    print(f"Embedding with '{args.embedder}' into '{manager.store.name}' (the slow step)...")
    report = manager.sync(storage, progress=print)
    docs = len(manager.registry())
    print(f"{len(manager.chunks())} chunks from {docs} documents -> {config.INDEX_DIR}")
    for doc_id, why in report.failed.items():
        print(f"  skipped {doc_id}: {why}")
    return 0 if not report.failed else 1


def _cmd_sync(args: argparse.Namespace) -> int:
    from paper_assistant.index import EmptyStorageError
    from paper_assistant.pipeline import Assistant

    try:
        report = Assistant().sync(allow_empty=args.allow_empty, progress=print)
    except EmptyStorageError as error:
        print(error)
        return 1
    print(
        f"added {len(report.added)}, updated {len(report.updated)}, removed {len(report.removed)}, "
        f"unchanged {len(report.unchanged)}, adopted {len(report.adopted)}"
    )
    for doc_id, why in report.failed.items():
        print(f"  failed {doc_id}: {why}")
    return 0 if not report.failed else 1


def _cmd_documents(args: argparse.Namespace) -> int:
    from paper_assistant.pipeline import Assistant

    for d in Assistant().documents():
        print(f"{d['doc_id']:<28} {d['n_chunks']:>4} chunks  {d['title'][:60]}")
    return 0


def _cmd_add(args: argparse.Namespace) -> int:
    from paper_assistant.pipeline import Assistant
    from paper_assistant.storage import doc_id_from_filename

    path = Path(args.path)
    result = Assistant().add_document(args.id or doc_id_from_filename(path.name), path.read_bytes())
    print(f"{result['doc_id']}: {result['status']} ({result['n_chunks']} chunks)")
    return 0


def _cmd_remove(args: argparse.Namespace) -> int:
    from paper_assistant.pipeline import Assistant

    if not Assistant().delete_document(args.doc_id):
        print(f"No document '{args.doc_id}'.")
        return 1
    print(f"Removed {args.doc_id}.")
    return 0


def _cmd_convert_vectors(args: argparse.Namespace) -> int:
    from paper_assistant.index import convert_vectors

    count = convert_vectors(config.INDEX_DIR, args.source, args.to)
    print(f"Copied {count} vectors from {args.source} to {args.to}. Use VECTOR_STORE={args.to}.")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    from paper_assistant.llm import get_provider
    from paper_assistant.pipeline import Assistant

    assistant = Assistant(
        provider=None if args.retrieval_only else get_provider(args.provider),
        vector_store=args.vector_store,
    )
    if args.retrieval_only:
        hits = assistant.retriever.search(args.question, k=args.k, mode=args.mode)
        for hit in hits:
            c = hit.chunk
            title = assistant.titles.get(c.paper_id, "")
            print(f"#{hit.rank}  [{c.paper_id}, p.{c.page}]  {title}")
            print(f"    {c.text[:300]}...\n")
        return 0

    answer = assistant.ask(args.question, k=args.k, mode=args.mode)
    print(answer.answer)
    for citation in answer.citations:
        print(f"  - {citation.paper_id}, p.{citation.page}")
    if answer.invalid_citations:
        print("Ignored citations that were not in the retrieved sources:", answer.invalid_citations)
    print(
        f"[{answer.provider}/{answer.model}] retrieval {answer.retrieval_ms:.0f} ms, "
        f"generation {answer.latency_ms:.0f} ms, tokens in/out "
        f"{answer.usage.input_tokens}/{answer.usage.output_tokens}"
    )
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="paper_assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("fetch", help="download the PDFs listed in data/papers.csv").set_defaults(
        func=_cmd_fetch
    )

    build = sub.add_parser("build-index", help="rebuild the whole index from storage")
    build.add_argument("--embedder", choices=EMBEDDERS, default="st")
    build.add_argument("--vector-store", choices=STORES, default=None)
    build.add_argument("--chunk-tokens", type=int, default=config.CHUNK_TOKENS)
    build.add_argument("--overlap-tokens", type=int, default=config.OVERLAP_TOKENS)
    build.add_argument("--drop-references", action="store_true")
    build.set_defaults(func=_cmd_build_index)

    sync = sub.add_parser("sync", help="index new/changed documents, drop removed ones")
    sync.add_argument("--allow-empty", action="store_true", help="allow deleting everything")
    sync.set_defaults(func=_cmd_sync)

    sub.add_parser("documents", help="list indexed documents").set_defaults(func=_cmd_documents)

    add = sub.add_parser("add", help="store and index one PDF")
    add.add_argument("path")
    add.add_argument("--id", default=None)
    add.set_defaults(func=_cmd_add)

    remove = sub.add_parser("remove", help="delete a document from storage and the index")
    remove.add_argument("doc_id")
    remove.set_defaults(func=_cmd_remove)

    convert = sub.add_parser("convert-vectors", help="copy vectors to another backend")
    convert.add_argument("--from", dest="source", choices=STORES, default="chroma")
    convert.add_argument("--to", choices=STORES, required=True)
    convert.set_defaults(func=_cmd_convert_vectors)

    ask = sub.add_parser("ask", help="ask a question (or just inspect retrieval)")
    ask.add_argument("question")
    ask.add_argument("--k", type=int, default=config.TOP_K)
    ask.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    ask.add_argument("--provider", choices=config.PROVIDERS, default=None)
    ask.add_argument("--vector-store", choices=STORES, default=None)
    ask.add_argument("--retrieval-only", action="store_true", help="print chunks, no LLM call")
    ask.set_defaults(func=_cmd_ask)

    args = parser.parse_args(argv)
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
