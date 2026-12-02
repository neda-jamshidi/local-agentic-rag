"""Current document-QA orchestration with explicit resource-degraded retrieval.

Request validation, process isolation and conservative source checks are shared
across retrieval modes. Resource degradation is explicitly labeled BM25-only.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
import time

from local_rag.core.artifacts import file_sha256, read_json, write_json
from local_rag.pipeline import registry_for
from local_rag.retrieval.hybrid import load_config
from local_rag.retrieval.service import RetrievalSnapshot
from local_rag.optimized_pipeline import validate_options
from local_rag.core.observability import event, exception, child_environment, span
from local_rag.retrieval.observability import sources, pipeline_observed, log_generation


def run_worker(root: Path, stage: str, payload: dict, output_dir: Path) -> dict:
    """Current worker transport, retaining historical artifacts and timeouts.

    Pass correlation only in this child's environment; never mutate the parent
    environment or worker implementation.
    """
    if stage not in {"retrieve", "rerank", "generate"}:
        raise ValueError("Unknown optimized worker stage")
    input_path, output_path = output_dir / f"{stage}-input.json", output_dir / f"{stage}-output.json"
    write_json(input_path, payload, immutable=True)
    command = [sys.executable, str(root / "scripts/rag_observed_worker.py"), stage,
               "--input", str(input_path), "--output", str(output_path)]
    started = time.perf_counter()
    event("worker.started", stage=stage)
    try:
        process = subprocess.run(command, cwd=root, text=True, capture_output=True,
                                 timeout=900 if stage == "generate" else 420, env=child_environment())
        observed = {"stage": stage, "returncode": process.returncode, "stdout": process.stdout, "stderr": process.stderr}
    except subprocess.TimeoutExpired as exc:
        exception("worker.timeout", exc, stage=stage)
        observed = {"stage": stage, "returncode": 124, "error": str(exc),
                    "stdout": exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout,
                    "stderr": exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr}
    observed["process_wall_seconds"] = time.perf_counter()-started
    write_json(output_dir / f"{stage}-process.json", observed, immutable=True)
    result = read_json(output_path) if output_path.exists() else {}
    event("worker.finished", level="ERROR" if observed["returncode"] or result.get("status") != "ok" else "INFO",
          stage=stage, returncode=observed["returncode"], status=result.get("status"),
          duration_ms=observed["process_wall_seconds"] * 1000)
    if observed["returncode"] or result.get("status") != "ok":
        detail = result.get("message") or observed.get("error") or "Worker did not return a valid completed result"
        raise RuntimeError(f"{stage} stage failed: {detail}")
    return {**result, "process_wall_seconds": observed["process_wall_seconds"]}


@pipeline_observed("rag.pipeline")
def run_optimized(root: Path, question: str, output_dir: Path, *, config_path=None, generation_id=None,
                  rerank=False, use_cache=True, cache_only=False, prompt_limit=1800, output_tokens=350,
                  max_cards=8, extractive_only=False, worker=run_worker) -> dict:
    started = time.perf_counter()
    if not isinstance(question, str) or not question.strip():
        raise ValueError("A nonempty question is required")
    options = validate_options(rerank=rerank, use_cache=use_cache, cache_only=cache_only, extractive_only=extractive_only,
                               prompt_limit=prompt_limit, output_tokens=output_tokens, max_cards=max_cards)
    root, output_dir = Path(root).resolve(), Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    config = load_config(root, config_path)
    config.setdefault("resource_fallback", True)
    snapshot = RetrievalSnapshot(registry_for(root), generation_id=generation_id)
    registry_sha = file_sha256(root / "config/references.json")
    record = {"question": question, "generation_id": snapshot.generation_id, "config": config, "options": options,
              "reference_registry_sha256": registry_sha,
              "dependency_lock_sha256": file_sha256(root / "requirements.lock.txt"),
              "dataset_access": "Runtime retrieval and generation do not read evaluation annotations",
              "status": "error", "stages": {}, "process_isolation": "Fresh sequential workers; no persistent heavy model"}
    write_json(output_dir / "request.json", record, immutable=True)
    try:
        retrieved = worker(root, "retrieve", {"question": question, "generation_id": snapshot.generation_id,
                           "config": config, "options": options}, output_dir)
        record["stages"]["retrieve"] = retrieved["process_wall_seconds"]
        retrieval = retrieved["retrieval"]
        if retrieval.get("generation_id") != snapshot.generation_id:
            raise RuntimeError("Retrieval changed the pinned corpus generation")
        event("retrieval.completed", generation_id=snapshot.generation_id,
              mode=retrieval.get("mode", "hybrid_rrf"), duration_ms=record["stages"]["retrieve"] * 1000)
        record["query_embedding_cache"] = retrieval.get("optimization")
        lexical_fallback = retrieval.get("mode") == "lexical_fallback"
        record["retrieval_mode"] = retrieval.get("mode", "hybrid_rrf")
        if lexical_fallback:
            selected = retrieval["branches"]["lexical"][:config["final_top_k"]]
            record["selected_method"] = "lexical_fallback"
            record["retrieval_limitation"] = retrieval.get("degradation_reason")
            if rerank:
                record["reranking_skipped"] = "Embedding resource preflight unavailable; using BM25 without loading another heavy model."
        elif rerank:
            ranked = worker(root, "rerank", {"question": question, "generation_id": snapshot.generation_id,
                            "config": config, "candidates": retrieval["rrf"]}, output_dir)
            record["stages"]["rerank"] = ranked["process_wall_seconds"]
            selected = ranked["results"]
            record["selected_method"] = "reranked"
        else:
            selected = retrieval["rrf"][:config["final_top_k"]]
            record["selected_method"] = "rrf"
        event("retrieval.selected", level="DEBUG", method=record["selected_method"],
              generation_id=snapshot.generation_id, results=sources(selected))
        if lexical_fallback:
            event("retrieval.fallback", level="WARNING", reason_code="embedding_model_unavailable",
                  selected_method="lexical_fallback", semantic_available=False, reranking_skipped=bool(rerank))
        write_json(output_dir / "selected-candidates.json", {"method": record["selected_method"],
                   "generation_id": snapshot.generation_id, "results": selected}, immutable=True)
        if file_sha256(root / "config/references.json") != registry_sha:
            raise RuntimeError("Reviewed reference registry changed during the request")
        from local_rag.references.expand import expand_dependencies
        dependency_start = time.perf_counter()
        expansion = expand_dependencies(root, snapshot, question, selected)
        record["stages"]["dependencies"] = time.perf_counter()-dependency_start
        if expansion.get("generation_id") != snapshot.generation_id:
            raise RuntimeError("Dependency expansion changed the pinned corpus generation")
        event("dependencies.checked", level="WARNING" if expansion.get("missing") or expansion.get("conflicts") else "INFO",
              duration_ms=record["stages"]["dependencies"] * 1000, generation_id=snapshot.generation_id,
              policy_status=(expansion.get("policy") or {}).get("status"),
              allow_procedure=(expansion.get("policy") or {}).get("allow_procedure"),
              coverage=expansion.get("coverage"), resolved_units=expansion.get("resolved_units", []),
              missing=[{key: row[key] for key in ("unit_id", "edge_id", "mandatory", "source_evidence_ids") if key in row}
                       for row in expansion.get("missing", []) if isinstance(row, dict)],
              conflicts=[{key: row[key] for key in ("conflict_id", "status", "evidence_ids", "governing_source", "resolution", "source_evidence_ids", "unit_ids", "id") if key in row}
                         for row in expansion.get("conflicts", []) if isinstance(row, dict)],
              evidence=sources(expansion.get("evidence")))
        write_json(output_dir / "dependencies.json", expansion, immutable=True)
        generated = worker(root, "generate", {"question": question, "generation_id": snapshot.generation_id,
                           "reference_registry_sha256": registry_sha, "expansion": expansion,
                           "ranked_chunks": selected, "options": options}, output_dir)
        record["stages"]["generate_and_validate"] = generated["process_wall_seconds"]
        if generated.get("generation_id") != snapshot.generation_id:
            raise RuntimeError("Answer changed the pinned corpus generation")
        if file_sha256(root / "config/references.json") != registry_sha:
            raise RuntimeError("Reviewed reference registry changed during generation")
        log_generation(generated)
        record["answer"] = generated["answer"]
        if lexical_fallback:
            record["answer"] = {**record["answer"], "retrieval_notice": {
                "mode": "lexical_fallback", "semantic_available": False,
                "reason_code": "embedding_model_unavailable", "reason": retrieval.get("degradation_reason")}}
        record["generation_skipped"] = generated.get("generation_skipped")
        record["contained_generation_error"] = generated.get("generation_error")
        record["status"] = "complete"
    except Exception as exc:
        exception("rag.pipeline_failed", exc)
        record["error"] = {"type": type(exc).__name__, "message": str(exc)}
        record["answer"] = {"status": "abstained", "mode": "pipeline_failure", "generated": False,
                            "answer_it": "Non posso fornire una risposta verificata: la pipeline locale non ha completato i controlli.",
                            "citations": [], "limitations": [str(exc)], "escalation": []}
    record["end_to_end_seconds"] = time.perf_counter()-started
    record["timing_scope"] = "Full request including fresh worker startup/imports, current model asset verification, cache IO, retrieval, optional reranking, model loading/release/switching, source expansion, compact generation/support validation or verified fallback, and artifact IO"
    event("rag.outcome", level="ERROR" if record["status"] == "error" else "INFO",
          status=record["status"], answer_status=record["answer"].get("status"),
          answer_mode=record["answer"].get("mode"), duration_ms=record["end_to_end_seconds"] * 1000,
          stage_seconds=record["stages"], reason_code="pipeline_failure" if record["status"] == "error" else "validated_source_policy",
          citations=sources(record["answer"].get("citations")))
    write_json(output_dir / "result.json", record, immutable=True)
    return record


def evaluate_optimized_batch(root: Path, output_dir: Path, *, config_path=None, generation_id=None,
                             rerank=False, use_cache=True, cache_only=False, prompt_limit=1800,
                             output_tokens=350, max_cards=8, extractive_only=False, request_runner=None):
    from evaluation.runners.retrieval import evaluate_results, matches_target
    root, output_dir = Path(root).resolve(), Path(output_dir).resolve()
    dataset_path = root / "data/evaluation/questions.json"
    if not dataset_path.is_file():
        raise ValueError("No local evaluation dataset: create data/evaluation/questions.json using the documented annotation schema")
    dataset_sha256 = file_sha256(dataset_path)
    dataset = read_json(dataset_path)
    options = validate_options(rerank=rerank, use_cache=use_cache, cache_only=cache_only, extractive_only=extractive_only,
                               prompt_limit=prompt_limit, output_tokens=output_tokens, max_cards=max_cards)
    snapshot = RetrievalSnapshot(registry_for(root), generation_id=generation_id)
    output_dir.mkdir(parents=True, exist_ok=False)
    runner = request_runner or run_optimized
    runs, requests, dependencies = [], [], []
    for question in dataset["questions"]:
        qid, directory = question["question_id"], output_dir / question["question_id"]
        print(json.dumps({"question_id": qid, "state": "started"}), flush=True)
        result = runner(root, question["question"], directory, config_path=config_path,
                        generation_id=snapshot.generation_id, rerank=rerank, use_cache=use_cache,
                        cache_only=cache_only, prompt_limit=prompt_limit, output_tokens=output_tokens,
                        max_cards=max_cards, extractive_only=extractive_only)
        requests.append({"question_id": qid, **result})
        retrieve_path, rerank_path = directory / "retrieve-output.json", directory / "rerank-output.json"
        if retrieve_path.exists() and read_json(retrieve_path).get("status") == "ok":
            retrieval = read_json(retrieve_path)["retrieval"]
            for method in ("lexical", "semantic"):
                if method in retrieval["baselines"]:
                    runs.append({"question_id": qid, **retrieval["baselines"][method]})
            degraded = retrieval.get("mode") == "lexical_fallback"
            runs.append({"question_id": qid, "question": question["question"],
                         "method": "lexical_fallback" if degraded else "rrf",
                         "generation_id": snapshot.generation_id,
                         "results": retrieval["branches"]["lexical"] if degraded else retrieval["rrf"]})
        if rerank_path.exists() and read_json(rerank_path).get("status") == "ok":
            runs.append({"question_id": qid, "question": question["question"], "method": "reranked",
                         "generation_id": snapshot.generation_id, "results": read_json(rerank_path)["results"]})
        dependency_path = directory / "dependencies.json"
        if dependency_path.exists():
            expanded = read_json(dependency_path)
            dependencies.append({"question_id": qid, "groups": [
                {"target_id": target["target_id"], "role": target["role"],
                 "evidence_ids": [unit["evidence_id"] for unit in expanded["evidence"] if matches_target(target, unit)]}
                for target in question["evidence_targets"]], "structural_coverage": expanded.get("coverage"),
                "scope": "Unchanged annotation matching on full expansion; not answer completeness or safety"})
        write_json(output_dir / "progress.json", {"completed": len(requests), "questions": len(dataset["questions"]), "last_question": qid})
        print(json.dumps({"question_id": qid, "state": result["status"], "answer_status": result["answer"].get("status"),
                          "mode": result["answer"].get("mode"), "end_to_end_seconds": result["end_to_end_seconds"]}), flush=True)
    write_json(output_dir / "retrieval_runs.json", {"runs": runs}, immutable=True)
    metrics = evaluate_results(dataset, runs)
    metrics["comparison_scope"] = "Measured retrieval methods only; resource-degraded BM25 is labeled lexical_fallback and has no semantic/RRF run. Reranked results exist only when executed. Frozen Phase 2 annotations; answer correctness is reviewed separately."
    write_json(output_dir / "retrieval_metrics.json", metrics, immutable=True)
    write_json(output_dir / "dependency_metrics.json", dependencies, immutable=True)
    write_json(output_dir / "answers.json", requests, immutable=True)
    summary = {"generation_id": snapshot.generation_id, "dataset_sha256": dataset_sha256, "options": options,
               "questions": len(requests), "completed_pipelines": sum(row["status"] == "complete" for row in requests),
               "end_to_end_seconds": [row["end_to_end_seconds"] for row in requests],
               "answer_statuses": [row["answer"].get("status") for row in requests],
               "answer_modes": [row["answer"].get("mode") for row in requests],
               "cache_hits": sum((row.get("query_embedding_cache") or {}).get("hits", 0) for row in requests),
               "cache_misses": sum((row.get("query_embedding_cache") or {}).get("misses", 0) for row in requests),
               "output_dir": str(output_dir)}
    write_json(output_dir / "summary.json", summary, immutable=True)
    return summary
