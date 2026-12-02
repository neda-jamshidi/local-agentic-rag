#!/usr/bin/env python3
"""Start the local FastAPI + Italian Streamlit demonstration; Ctrl-C stops both."""
from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import uuid

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from local_rag.core.observability import child_environment, configure_logging, event, exception


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--ui-port", type=int, default=8501)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/phase5")
    args = parser.parse_args()
    configure_logging(ROOT)
    event("application.launch_requested", api_port=args.api_port, ui_port=args.ui_port)
    data_dir = args.data_dir.resolve()
    if not data_dir.is_relative_to(ROOT):
        parser.error("La directory deve rimanere nel progetto locale")
    if args.api_port == args.ui_port or any(not 1024 <= p <= 65535 for p in (args.api_port, args.ui_port)):
        parser.error("Scegli due porte locali distinte tra 1024 e 65535")
    # Bind checks prevent accidentally attaching to or stopping another service.
    for port in (args.api_port, args.ui_port):
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", port))
        except OSError:
            event("application.port_unavailable", level="WARNING", port=port)
            parser.error(f"Porta {port} occupata. Arresta il tuo servizio o scegli un'altra porta.")
    logs_dir = data_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    processes, handles = [], []
    env = {**child_environment(), "LOCAL_RAG_BACKEND_URL": f"http://127.0.0.1:{args.api_port}",
           "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"}

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)

    def launch(name, command):
        handle = (logs_dir / f"{run_id}-{name}.log").open("x")
        handles.append(handle)
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        processes.append(process)
        event("application.child_started", component=name, child_pid=process.pid)
        return process

    def ready(process, url):
        deadline = time.monotonic() + 45
        with httpx.Client(trust_env=False, timeout=1, follow_redirects=False) as client:
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("Un servizio si è arrestato durante l'avvio")
                try:
                    if client.get(url).status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(.2)
        raise RuntimeError("Tempo di avvio superato")

    code = 0
    try:
        api = launch("api", [sys.executable, str(ROOT / "scripts/agent.py"), "--port", str(args.api_port),
                             "--data-dir", str(data_dir)])
        ready(api, env["LOCAL_RAG_BACKEND_URL"] + "/health")
        ui = launch("ui", [sys.executable, "-m", "streamlit", "run", str(ROOT / "scripts/dashboard.py"),
                            "--server.address", "127.0.0.1", "--server.port", str(args.ui_port),
                            "--server.headless", "true", "--browser.gatherUsageStats", "false"])
        ready(ui, f"http://127.0.0.1:{args.ui_port}/_stcore/health")
        event("application.ready", api_port=args.api_port, ui_port=args.ui_port)
        print(f"Demo pronta: http://127.0.0.1:{args.ui_port}\nBackend: {env['LOCAL_RAG_BACKEND_URL']}\n"
              f"Dati SIMULATI persistenti: {data_dir}\nLog centralizzato: {ROOT / 'logs/app.log'}\n"
              f"Log processi: {logs_dir}\nCtrl-C arresta entrambi i servizi.", flush=True)
        while all(process.poll() is None for process in processes):
            time.sleep(.5)
        raise RuntimeError("Un servizio si è arrestato; controlla i log")
    except KeyboardInterrupt:
        print("\nArresto della demo. Sessioni e bozze restano salvate.", flush=True)
    except (OSError, RuntimeError) as exc:
        exception("application.launch_failed", exc)
        print(f"Avvio fallito: {exc}. Log in {logs_dir}", file=sys.stderr)
        code = 1
    finally:
        # Only terminate children launched by this invocation.
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
        for process in reversed(processes):
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        for handle in handles:
            handle.close()
        event("application.stopped", returncode=code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
