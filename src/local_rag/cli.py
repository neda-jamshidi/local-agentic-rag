from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from local_rag.core.artifacts import configure_offline, file_sha256, read_json, write_json
from local_rag.core.observability import configure_logging, event, exception
from local_rag.models.embedding import BGEEmbedder
from local_rag.pipeline import index_generation, registry_for, stage_corpus, validate_indexes
from local_rag.retrieval.service import RetrievalSnapshot


ROOT = Path(__file__).resolve().parents[2]


def evaluate(root, output, *, generation_id=None, top_k=8):
    from evaluation.runners.retrieval import evaluate_results
    dataset_path = root / "data/evaluation/questions.json"
    dataset = read_json(dataset_path)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    snapshot = RetrievalSnapshot(registry_for(root), generation_id=generation_id)
    runs = []
    for item in dataset["questions"]:
        run = snapshot.retrieve(item["question"], method="lexical", top_k=top_k)
        runs.append({"question_id": item["question_id"], **run})
    write_json(output / "lexical_outputs.json", {"runs": runs}, immutable=True)
    with BGEEmbedder(root, max_tokens=snapshot.generation["config"]["max_tokens"]) as embedder:
        for item in dataset["questions"]:
            run = snapshot.retrieve(item["question"], method="semantic", embedder=embedder, top_k=top_k)
            runs.append({"question_id": item["question_id"], **run})
    # Preserve raw evidence before evaluation; scorer failures never erase observations.
    write_json(output / "retrieval_outputs.json", {"runs": runs}, immutable=True)
    metrics = evaluate_results(dataset, runs)
    write_json(output / "metrics.json", metrics, immutable=True)
    manifest = {"generation_id": snapshot.generation_id,
                "dataset_sha256": file_sha256(dataset_path), "top_k": top_k,
                "dependency_lock_sha256": file_sha256(root / "requirements.lock.txt"),
                "generation_definition_hash": snapshot.generation["definition_hash"],
                "embedding_model_revision": embedder.identity["revision"],
                "model_metrics": embedder.metrics, "questions": len(dataset["questions"]),
                "runs": len(runs), "output_dir": str(output),
                "scope": "Independent retrieval only; no answers, fusion, expansion, reranking, tools, or RAGAS"}
    write_json(output / "run_manifest.json", manifest, immutable=True)
    return manifest


def build_parser():
    parser = argparse.ArgumentParser(description="Local Agentic RAG Phase 2: local ingestion and independent retrieval")
    parser.add_argument("--root", type=Path, default=ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="Extract, chunk, and stage the explicitly reviewed corpus")
    ingest.add_argument("--manifest", type=Path)
    ingest.add_argument("--max-tokens", type=int, default=256)
    ingest.add_argument("--overlap-tokens", type=int, default=40)
    ingest.add_argument("--output", type=Path)
    index = sub.add_parser("index", help="Build both indexes; only --activate publishes them")
    index.add_argument("--generation")
    index.add_argument("--activate", action="store_true")
    index.add_argument("--decision", default="")
    index.add_argument("--output", type=Path)
    activate = sub.add_parser("activate", help="Validate both existing indexes and atomically publish a reviewed generation")
    activate.add_argument("generation")
    activate.add_argument("--decision", required=True)
    query = sub.add_parser("retrieve", help="Return source evidence, not generated maintenance advice")
    query.add_argument("--method", choices=("lexical", "semantic"), required=True)
    query.add_argument("--query", required=True)
    query.add_argument("--generation")
    query.add_argument("--top-k", type=int, default=8)
    query.add_argument("--document", action="append")
    query.add_argument("--scope")
    query.add_argument("--output", type=Path)
    evaluation = sub.add_parser("evaluate", help="Measure both branches using a private local annotation dataset")
    evaluation.add_argument("--generation")
    evaluation.add_argument("--top-k", type=int, default=8)
    evaluation.add_argument("--output", type=Path, required=True, help="New result directory")
    sub.add_parser("versions", help="List document versions, staged generations, and the active pointer")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    root = args.root.resolve()
    configure_offline(root)
    configure_logging(root)
    event("cli.started", command=args.command)
    if args.command != "evaluate" and getattr(args, "output", None) and args.output.exists():
        parser.error("Output already exists; choose a new path to preserve earlier observations")
    start = time.perf_counter()
    try:
        if args.command == "ingest":
            result = stage_corpus(root, manifest_path=args.manifest, max_tokens=args.max_tokens, overlap_tokens=args.overlap_tokens)
        elif args.command == "index":
            generation = args.generation or read_json(root / "data/extracted/staged.json")["generation_id"]
            result = index_generation(root, generation, activate=args.activate, decision=args.decision)
        elif args.command == "activate":
            registry = registry_for(root)
            result = validate_indexes(registry, args.generation)
            registry.publish_generation(args.generation, decision=args.decision)
            result["active_generation"] = args.generation
        elif args.command == "retrieve":
            snapshot = RetrievalSnapshot(registry_for(root), generation_id=args.generation)
            options = {"method": args.method, "top_k": args.top_k, "document_ids": args.document, "scope": args.scope}
            if args.method == "semantic":
                with BGEEmbedder(root, max_tokens=snapshot.generation["config"]["max_tokens"]) as embedder:
                    result = snapshot.retrieve(args.query, embedder=embedder, **options)
                result["model_metrics"] = embedder.metrics
            else:
                result = snapshot.retrieve(args.query, **options)
        elif args.command == "evaluate":
            result = evaluate(root, args.output, generation_id=args.generation, top_k=args.top_k)
        else:
            registry = registry_for(root)
            result = {"versions": registry.list_versions(), "generations": registry.list_generations(),
                      "active_versions": registry.get_active_versions()}
        result["command_seconds"] = time.perf_counter() - start
        event("cli.completed", command=args.command, duration_ms=result["command_seconds"]*1000)
        if args.command != "evaluate" and getattr(args, "output", None):
            write_json(args.output, result, immutable=True)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as exc:
        exception("cli.failed", exc, command=args.command, duration_ms=(time.perf_counter()-start)*1000)
        failure = {"status": "error", "type": type(exc).__name__, "message": str(exc),
                   "command_seconds": time.perf_counter() - start}
        if args.command != "evaluate" and getattr(args, "output", None) and not args.output.exists():
            write_json(args.output, failure, immutable=True)
        print(json.dumps(failure, indent=2, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
