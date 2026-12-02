#!/usr/bin/env python3
"""Run stdlib unittest and optionally save measured results; never load model weights."""
import argparse
import json
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from local_rag.core.artifacts import configure_offline, write_json


class RecordedResult(unittest.TextTestResult):
    def startTest(self, test):
        self.start = time.perf_counter()
        super().startTest(test)

    def stopTest(self, test):
        if not hasattr(self, "timings"):
            self.timings = []
        self.timings.append({"test": test.id(), "seconds": time.perf_counter() - self.start})
        super().stopTest(test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Use a new output path to preserve earlier results")
    configure_offline(ROOT)
    start = time.perf_counter()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
    result = unittest.TextTestRunner(verbosity=2, resultclass=RecordedResult).run(suite)
    report = {"tests_run": result.testsRun, "successful": result.wasSuccessful(),
              "failures": [{"test": t.id(), "traceback": trace} for t, trace in result.failures],
              "errors": [{"test": t.id(), "traceback": trace} for t, trace in result.errors],
              "skipped": [{"test": t.id(), "reason": reason} for t, reason in result.skipped],
              "seconds": time.perf_counter() - start, "timings": getattr(result, "timings", []),
              "scope": "Public unit/integration tests with synthetic fixtures and model inference doubles; no real-model benchmark"}
    if args.output:
        write_json(args.output, report, immutable=True)
    print(json.dumps({k: v for k, v in report.items() if k != "timings"}, indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
