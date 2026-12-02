#!/usr/bin/env python3
"""Serve the Phase 4 local simulated agent; no model download or UI startup."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/phase4")
    args = parser.parse_args()
    directory = args.data_dir.resolve()
    if not directory.is_relative_to(ROOT):
        parser.error("Operational/checkpoint storage must remain inside the current local project")
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a local unprivileged port")
    from local_rag.core.artifacts import configure_offline
    configure_offline(ROOT)
    from local_rag.core.observability import configure_logging, event, span
    configure_logging(ROOT)
    event("application.backend_starting", port=args.port)
    from local_rag.agentic.api import create_app
    import uvicorn
    with span("application.backend_lifetime"):
        app = create_app(ROOT, directory, base_url=f"http://127.0.0.1:{args.port}")
        uvicorn.run(app, host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()
