#!/usr/bin/env python3
"""Register existing local BGE snapshots without copying or downloading models."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from local_rag.models.assets import register_models, verified_identity


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--bge-m3", type=Path, help="Existing BAAI/bge-m3 snapshot directory")
    parser.add_argument("--reranker", type=Path, help="Existing BAAI/bge-reranker-v2-m3 snapshot directory (optional)")
    parser.add_argument("--update", action="store_true", help="Explicitly replace changed registrations after local review")
    parser.add_argument("--check", action="store_true", help="Verify all registered hashes; do not load models or contact a service")
    args = parser.parse_args(argv)
    selections = {name: path for name, path in (("bge-m3", args.bge_m3), ("bge-reranker-v2-m3", args.reranker)) if path is not None}
    if not selections and not args.check:
        parser.error("Provide --bge-m3 and/or --reranker, or use --check")
    try:
        if selections:
            register_models(args.root, selections, update=args.update)
            print("Local model references registered in config/models.local.json (keep this file private).")
        if args.check:
            from local_rag.models.assets import _read_manifest
            for entry in _read_manifest(args.root)["models"]:
                verified_identity(args.root, entry["repo"], verify_weights=True)
                print(f"Verified local asset hashes: {entry['repo']}")
    except (ValueError, OSError) as exc:
        print(f"Model registration failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
