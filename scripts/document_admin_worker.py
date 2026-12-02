#!/usr/bin/env python3
"""One local document build; release all BGE resources when the process exits."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--job-id', required=True)
    args = parser.parse_args()
    if not args.root.resolve().is_relative_to(ROOT):
        parser.error('Document processing must remain inside the current local project')
    from local_rag.document_admin.service import DocumentAdmin
    from local_rag.core.artifacts import configure_offline
    configure_offline(args.root)
    from local_rag.core.observability import configure_logging, event, span
    configure_logging(args.root)
    event("admin.worker_initialized", job_id=args.job_id)
    service = DocumentAdmin(args.root, start_jobs=False, recover_interrupted=False)
    with span("admin.worker_execution", job_id=args.job_id):
        result = service.process(args.job_id)
    event("admin.worker_result", job_id=args.job_id, status=result["status"])
    print(result['message'])
    return int(result['status'] != 'ready')


if __name__ == '__main__':
    raise SystemExit(main())
