#!/usr/bin/env python3
"""One isolated Phase 3B stage; no persistent heavy model across requests."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from local_rag.core.artifacts import configure_offline, file_sha256, read_json, write_json


def generate(payload):
    from local_rag.pipeline import registry_for
    from local_rag.retrieval.service import RetrievalSnapshot
    from local_rag.generation.evidence import build_evidence_cards, verified_extractive_fallback
    from local_rag.generation.simple import prepare_request, safety_decision, validate_candidate, support_request, finalize
    from local_rag.models.local_chat import LightQwenTokenizer
    from local_rag.models.lm_studio import LocalQwen
    from local_rag.core.resources import RSSSampler

    snapshot = RetrievalSnapshot(registry_for(ROOT), generation_id=payload["generation_id"])
    if file_sha256(ROOT / "config/references.json") != payload["reference_registry_sha256"]:
        raise RuntimeError("Reviewed reference registry changed before generation")
    options = payload["options"]
    start = time.perf_counter()
    packet = build_evidence_cards(ROOT, snapshot, payload["question"], payload["expansion"],
                                  payload["ranked_chunks"], max_cards=options["max_cards"])
    preflight = safety_decision(packet)
    result = {"generation_id": snapshot.generation_id, "packet": packet, "safety_preflight": preflight,
              "packet_seconds": time.perf_counter()-start, "request": None, "draft_response": None,
              "candidate_validation": None, "support_request": None, "support_response": None,
              "generation_error": None, "generation_skipped": None, "tokenizer_metrics": None,
              "tokenizer_identity": None, "model_metrics": None}
    if not preflight["passed"] or not packet["cards"] or options.get("extractive_only", False):
        reason = (preflight["reason"] if not preflight["passed"] else "No verified factual evidence cards" if not packet["cards"]
                  else "Explicit extractive-only request; Qwen generation was not attempted")
        result["generation_skipped"] = reason
        result["answer"] = verified_extractive_fallback(ROOT, snapshot, packet, reason=reason, max_cards=8)
        return result
    model = sampler = None
    try:
        tokenizer = LightQwenTokenizer(ROOT)
        result["tokenizer_metrics"], result["tokenizer_identity"] = tokenizer.metrics, tokenizer.identity
        request = prepare_request(packet, tokenizer, prompt_limit=options["prompt_limit"],
                                  output_tokens=options["output_tokens"], context_limit=4096)
        result["request"] = request
        model = LocalQwen(ROOT, tokenizer, context_limit=4096)
        sampler = RSSSampler()
        sampler.start()
        with model:
            draft = model.complete(request["messages"], request["schema"], max_tokens=options["output_tokens"], purpose="answer")
            result["draft_response"] = draft
            checked = validate_candidate(ROOT, snapshot, request, "" if draft.get("error") else draft["content"])
            if draft.get("error"):
                checked["errors"].append(draft["error"])
                checked["valid"] = False
            result["candidate_validation"] = checked
            support = support_request(request, checked, tokenizer)
            result["support_request"] = support
            support_raw = None
            if support and not support.get("blocked"):
                response = model.complete(support["messages"], support["schema"], max_tokens=100, purpose="support")
                result["support_response"] = response
                if not response.get("error"):
                    support_raw = response["content"]
            result["answer"] = finalize(ROOT, snapshot, packet, request, checked, support_raw)
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        observation = getattr(exc, "request_observation", None) or (model.last_request_observation if model else None)
        if observation is not None:
            error["request_observation"] = observation
        result["generation_error"] = error
        if model is not None:
            cleanup_required = bool(model.loaded or model.load_attempted or model.metrics.get("load") or model.metrics.get("unload"))
            cleanup_verified = (model.metrics.get("after_unload") or {}).get("loaded_instances") == []
            if cleanup_required and not cleanup_verified:
                exc.worker_observation = result
                exc.model_metrics = model.metrics
                raise
        result["answer"] = verified_extractive_fallback(ROOT, snapshot, packet,
                                  reason=f"Local generation unavailable or rejected: {type(exc).__name__}: {exc}", max_cards=8)
    finally:
        if model is not None:
            result["model_metrics"] = model.metrics
        if sampler is not None:
            observed = sampler.finish()
            observed["phase3b_scope"] = "Sampled from immediately before Qwen load through managed unload; host RSS is not total MLX/Metal physical memory"
            model.metrics["sampled_lm_host_rss"] = observed
    if file_sha256(ROOT / "config/references.json") != payload["reference_registry_sha256"]:
        raise RuntimeError("Reviewed reference registry changed during generation")
    return result


def work(stage, payload):
    configure_offline(ROOT)
    if stage == "retrieve":
        from local_rag.pipeline import registry_for
        from local_rag.retrieval.service import RetrievalSnapshot
        from local_rag.retrieval.optimized import collect_candidates_optimized
        snapshot = RetrievalSnapshot(registry_for(ROOT), generation_id=payload["generation_id"])
        options = payload["options"]
        retrieval = collect_candidates_optimized(ROOT, snapshot, payload["question"], payload["config"],
                                                 use_cache=options["use_cache"], cache_only=options["cache_only"])
        return {"retrieval": retrieval, "model_metrics": retrieval["optimization"]["model_metrics"]}
    if stage == "rerank":
        from local_rag.models.reranker import BGEReranker
        with BGEReranker(ROOT, max_tokens=payload["config"]["reranker_max_tokens"]) as model:
            ranked = model.rerank(payload["question"], payload["candidates"], top_k=payload["config"]["final_top_k"])
        return {"generation_id": payload["generation_id"], "results": ranked,
                "model_metrics": model.metrics, "model_identity": model.identity}
    if stage == "generate":
        return generate(payload)
    raise ValueError("Unknown optimized stage")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("retrieve", "rerank", "generate"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Refusing to overwrite recorded results")
    started = time.perf_counter()
    try:
        result = {"status": "ok", **work(args.stage, read_json(args.input))}
    except Exception as exc:
        result = {"status": "error", "error_type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        for field in ("request_observation", "model_metrics", "worker_observation"):
            if getattr(exc, field, None) is not None:
                result[field] = getattr(exc, field)
    result.update(stage=args.stage, worker_seconds=time.perf_counter()-started)
    write_json(args.output, result, immutable=True)
    print(json.dumps({"stage": args.stage, "status": result["status"], "worker_seconds": result["worker_seconds"]}), flush=True)
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
