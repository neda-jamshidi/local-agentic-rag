#!/usr/bin/env python3
"""Isolated one-heavy-model worker for the local Phase 3 CLI."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from local_rag.core.artifacts import configure_offline, read_json, write_json
from local_rag.core.observability import event, exception, observed, log_context
from local_rag.retrieval.observability import log_generation


@observed("worker.stage")
def work(stage, payload):
    configure_offline(ROOT)
    if stage == "retrieve":
        from local_rag.pipeline import registry_for
        from local_rag.models.embedding import BGEEmbedder
        from local_rag.retrieval.service import RetrievalSnapshot
        from local_rag.retrieval.hybrid import collect_candidates
        snapshot = RetrievalSnapshot(registry_for(ROOT), generation_id=payload["generation_id"])
        with BGEEmbedder(ROOT, max_tokens=256) as model:
            result = collect_candidates(snapshot, payload["question"], model, payload["config"])
        return {"retrieval": result, "model_metrics": model.metrics}
    if stage == "rerank":
        from local_rag.models.reranker import BGEReranker
        with BGEReranker(ROOT, max_tokens=payload["config"]["reranker_max_tokens"]) as model:
            ranked = model.rerank(payload["question"], payload["candidates"], top_k=payload["config"]["final_top_k"])
        return {"results": ranked, "model_metrics": model.metrics, "model_identity": model.identity}
    if stage == "generate":
        from local_rag.models.lm_studio import LocalQwen, QwenTokenizer
        from local_rag.models.observed_chat import ObservedQwen
        from local_rag.generation.grounding import prepare_context, validate_draft, build_judge_request, finalize_answer
        tokenizer = QwenTokenizer(ROOT)
        context = prepare_context(payload["question"], payload["expansion"], tokenizer,
                                  context_limit=4096, output_reserve=800)
        draft_response, judge_response = None, None
        # Read-only RSS sampling is diagnostic and is not the full
        # MLX/Metal footprint and includes shared LM Studio host processes.
        from local_rag.core.resources import RSSSampler
        sampler = RSSSampler()
        sampler.start()
        model = ObservedQwen(LocalQwen(ROOT, tokenizer))
        try:
            with model:
                draft_response = model.complete(context["messages"], context["schema"], max_tokens=800, purpose="answer")
                raw = draft_response["content"] if not draft_response.get("error") else ""
                draft = validate_draft(raw, context)
                request = build_judge_request(draft, context, tokenizer)
                if request.get("required"):
                    judge_response = model.complete(request["messages"], request["schema"],
                                                    max_tokens=request.get("output_reserve", 500), purpose="support")
                judge_raw = judge_response["content"] if judge_response and not judge_response.get("error") else None
                final = finalize_answer(draft, context, judge_raw)
        except Exception as exc:
            exc.model_metrics = model.metrics
            raise
        finally:
            model.metrics["sampled_lm_host_rss"] = sampler.finish()
        return {"context": context, "draft_response": draft_response, "draft_validation": draft,
                "judge_request": request, "judge_response": judge_response, "answer": final, "model_metrics": model.metrics}
    raise ValueError("Unknown stage")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("retrieve", "rerank", "generate"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite recorded worker results")
    start = time.perf_counter()
    payload = {}
    try:
        payload = read_json(args.input)
        with log_context(sensitive_values=(payload.get("question", ""),)):
            result = {"status": "ok", **work(args.stage, payload)}
    except Exception as exc:
        with log_context(sensitive_values=(payload.get("question", ""),) if isinstance(payload, dict) else ()):
            exception("worker.failed", exc, stage=args.stage)
        result = {"status": "error", "error_type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        for field in ("request_observation", "model_metrics"):
            if getattr(exc, field, None) is not None:
                result[field] = getattr(exc, field)
    result.update(stage=args.stage, worker_seconds=time.perf_counter()-start)
    event("worker.result", stage=args.stage, status=result["status"], duration_ms=result["worker_seconds"]*1000)
    if args.stage == "generate" and result["status"] == "ok":
        log_generation(result)
    write_json(args.output, result, immutable=True)
    print(json.dumps({"stage": args.stage, "status": result["status"], "worker_seconds": result["worker_seconds"]}), flush=True)
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
