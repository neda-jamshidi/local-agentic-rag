"""Read-only sampling of local model-host resident memory.

This is diagnostic RSS, not a measure of unique physical or Metal memory. It
never loads, unloads, inspects model contents, or changes any process.
"""
from __future__ import annotations

import os
import re
import subprocess
import threading
from typing import Any


def backend_rss() -> list[dict[str, Any]]:
    """Read candidate backend RSS; process matching is explicitly heuristic."""
    completed = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,rss=,comm="],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    )
    processes: dict[int, dict[str, Any]] = {}
    for line in completed.stdout.splitlines():
        fields = line.strip().split(None, 3)
        if len(fields) != 4:
            continue
        pid, ppid, rss, command = fields
        try:
            processes[int(pid)] = {
                "pid": int(pid),
                "ppid": int(ppid),
                "rss_kib": int(rss),
                "comm": command,
            }
        except ValueError:
            continue
    own_pid = os.getpid()
    selected = {
        pid: {**process, "selection_reason": "root_match", "matched_root_pid": pid}
        for pid, process in processes.items()
        if pid != own_pid
        and re.search(r"lm[ -]?studio|llmster|mlx|llama-server", process["comm"], re.I)
    }
    # Backends can be generically named Python processes. Follow the complete
    # parent chain within this snapshot rather than filtering their names.
    changed = True
    while changed:
        changed = False
        for pid, process in processes.items():
            if pid == own_pid or pid in selected or process["ppid"] not in selected:
                continue
            selected[pid] = {
                **process,
                "selection_reason": "descendant",
                "matched_root_pid": selected[process["ppid"]]["matched_root_pid"],
            }
            changed = True
    return sorted(selected.values(), key=lambda process: process["pid"])


class RSSSampler:
    def __init__(self) -> None:
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.baseline: list[dict[str, Any]] = []
        self.final: list[dict[str, Any]] = []
        self.peaks: dict[int, dict[str, Any]] = {}
        self.peak_sum_kib = 0
        self.samples = 0
        self.errors: list[str] = []

    def sample(self) -> bool:
        try:
            processes = backend_rss()
        except (OSError, subprocess.SubprocessError) as exc:
            self.errors.append(f"{type(exc).__name__}: {str(exc)[:500]}")
            return False
        if self.samples == 0:
            self.baseline = processes
        self.final = processes
        self.samples += 1
        self.peak_sum_kib = max(self.peak_sum_kib, sum(p["rss_kib"] for p in processes))
        for process in processes:
            old = self.peaks.get(process["pid"])
            if old is None or process["rss_kib"] > old["peak_rss_kib"]:
                self.peaks[process["pid"]] = {
                    "pid": process["pid"],
                    "ppid": process["ppid"],
                    "comm": process["comm"],
                    "selection_reason": process["selection_reason"],
                    "matched_root_pid": process["matched_root_pid"],
                    "peak_rss_kib": process["rss_kib"],
                }
        return True

    def start(self) -> None:
        if not self.sample():
            return

        def loop() -> None:
            while not self.stop_event.wait(0.25):
                if not self.sample():
                    break

        self.thread = threading.Thread(target=loop, name="lm-rss-sampler", daemon=True)
        self.thread.start()

    def finish(self) -> dict[str, Any]:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=6)
        if not self.errors:
            self.sample()
        return {
            "method": "ps -axo pid=,ppid=,rss=,comm=; sampled approximately every 0.25 s",
            "process_filter": "LM Studio/lmstudio/llmster/mlx/llama-server roots plus transitive descendants, excluding this Python process",
            "baseline": self.baseline,
            "final": self.final,
            "per_pid_peak": sorted(self.peaks.values(), key=lambda process: process["pid"]),
            "peak_sampled_sum_rss_kib": self.peak_sum_kib,
            "samples": self.samples,
            "errors": self.errors,
            "limitations": [
                "RSS sums may double-count shared pages and are not unique physical unified-memory use.",
                "Metal allocations, caches, and orphaned backends outside the matched process trees may be missed.",
                "GUI/helper processes and other preexisting models may be included.",
                "Sampled peaks can miss short-lived allocations; only the interval between start and finish is observed.",
            ],
        }

