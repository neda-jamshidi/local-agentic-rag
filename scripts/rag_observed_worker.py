#!/usr/bin/env python3
"""Current logged worker boundary; the historical Phase 3B worker is untouched."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from local_rag.core.artifacts import read_json, write_json
from local_rag.core.observability import event, exception, log_context, span
from local_rag.retrieval.observability import log_generation
from scripts.rag_optimized_worker import work


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("retrieve", "rerank", "generate"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Refusing to overwrite recorded results")
    started = time.perf_counter()
    payload = {}
    try:
        payload = read_json(args.input)
        with log_context(sensitive_values=(payload.get("question", ""),)):
            with span("worker.stage", stage=args.stage):
                result = {"status": "ok", **work(args.stage, payload)}
    except Exception as exc:
        with log_context(sensitive_values=(payload.get("question", ""),) if isinstance(payload, dict) else ()):
            exception("worker.failed", exc, stage=args.stage)
        result = {"status": "error", "error_type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        for field in ("request_observation", "model_metrics", "worker_observation"):
            if getattr(exc, field, None) is not None:
                result[field] = getattr(exc, field)
    result.update(stage=args.stage, worker_seconds=time.perf_counter()-started)
    event("worker.result", stage=args.stage, status=result["status"], duration_ms=result["worker_seconds"]*1000)
    if args.stage == "generate" and result["status"] == "ok":
        log_generation(result)
    write_json(args.output, result, immutable=True)
    print(json.dumps({"stage": args.stage, "status": result["status"], "worker_seconds": result["worker_seconds"]}), flush=True)
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
