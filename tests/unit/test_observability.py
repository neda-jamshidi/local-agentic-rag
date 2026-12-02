"""Central logger privacy, process safety and correlation; no model inference."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from local_rag.core.observability import (
    child_environment, configure_logging, current_context, event, exception,
    fingerprint, log_context, logging_health, observed, sanitize, span,
)


class ObservabilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.scope = log_context(root=self.root, request_id="REQ-test", session_id="S-test")
        self.scope.__enter__()
        self.addCleanup(self.scope.__exit__, None, None, None)
        self.env = patch.dict(os.environ, {"LOCAL_RAG_LOG_LEVEL": "DEBUG", "LOCAL_RAG_LOG_MAX_BYTES": "5242880", "LOCAL_RAG_LOG_BACKUP_COUNT": "5"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def rows(self):
        return [json.loads(line) for path in (self.root / "logs").glob("app.log*")
                for line in path.read_text().splitlines()]

    def test_envelope_levels_append_and_idempotent_setup(self):
        expected = self.root / "logs/app.log"
        for level in ("DEBUG", "INFO", "WARNING", "ERROR"):
            self.assertEqual(configure_logging(self.root), expected)
            event("test.event", level=level, duration_ms=1.2)
        rows = self.rows()
        self.assertEqual(len(rows), 4)
        self.assertEqual([r["level"] for r in rows], ["DEBUG", "INFO", "WARNING", "ERROR"])
        self.assertTrue(all(r["request_id"] == "REQ-test" and r["session_id"] == "S-test" for r in rows))
        self.assertTrue(all(r["timestamp"].endswith("+00:00") and r["pid"] == os.getpid() for r in rows))
        self.assertEqual(rows[0]["fields"]["duration_ms"], 1.2)
        self.assertEqual(expected.stat().st_mode & 0o777, 0o600)

    def test_safe_numeric_budgets_and_digests_survive_redaction(self):
        event("test.metrics", prompt_tokens=42, prompt_limit=1800, payload_hash="a" * 64,
              raw_prompt="private", prompt_token_budget="private text", payload_sha256="not a digest")
        data = self.rows()[0]["fields"]
        self.assertEqual(data["prompt_tokens"], 42)
        self.assertEqual(data["prompt_limit"], 1800)
        self.assertEqual(data["payload_hash"], "a" * 64)
        self.assertEqual(data["raw_prompt"], "[REDACTED]")
        self.assertEqual(data["prompt_token_budget"], "[REDACTED]")
        self.assertEqual(data["payload_sha256"], "[REDACTED]")

    def test_nested_context_restores_and_environment_is_not_mutated(self):
        before = dict(os.environ)
        with log_context(request_id="REQ-child", session_id="S-child"):
            env = child_environment()
            self.assertEqual(env["LOCAL_RAG_REQUEST_ID"], "REQ-child")
            self.assertEqual(env["LOCAL_RAG_SESSION_ID"], "S-child")
            self.assertEqual(env["LOCAL_RAG_LOG_ROOT"], str(self.root))
        self.assertEqual(current_context()["request_id"], "REQ-test")
        self.assertEqual(dict(os.environ), before)

    def test_private_inputs_nested_payloads_and_credentials_are_redacted(self):
        with log_context(sensitive_values=("Mario Rossi needs help",)):
            event("test.private", query="Mario Rossi needs help", payload={"arbitrary": "private report"}, raw_response="raw private response", system_prompt="private prompt",
                  nested={"Password": "swordfish", "api-key": "secret-value", "authorization": "Bearer abc", "email": "a@example.com"},
                  reason="Mario Rossi needs help password=supersecret a@example.com +39 333 123 4567 /" + "Users" + "/privateuser/project Bearer abc.xyz",
                  endpoint="https://alice:pwd@localhost:1234/x?api_key=abc", object_value=object())
        raw = (self.root / "logs/app.log").read_text()
        for secret in ("Mario Rossi", "private report", "raw private response", "private prompt", "swordfish", "secret-value", "supersecret", "a@example.com", "privateuser", "abc.xyz", "alice:pwd", "333 123", "object at"):
            self.assertNotIn(secret, raw)
        self.assertIn("[REDACTED]", raw)

    def test_exception_retains_complete_frames_and_cause_without_source_or_locals(self):
        def inner():
            private_local = "local-secret-must-not-leak"
            raise ValueError("bad password=abc123 for 'Mario Rossi' email=a@example.com")
        try:
            try:
                inner()
            except ValueError as exc:
                raise RuntimeError("wrapper failure") from exc
        except RuntimeError as exc:
            exception("test.failed", exc)
        detail = self.rows()[0]["fields"]["exception"]
        self.assertEqual(detail["type"], "RuntimeError")
        self.assertEqual(detail["cause"]["type"], "ValueError")
        self.assertEqual(detail["cause"]["frames"][-1]["function"], "inner")
        self.assertGreaterEqual(len(detail["cause"]["frames"]), 2)
        raw = (self.root / "logs/app.log").read_text()
        for secret in ("local-secret-must-not-leak", "abc123", "Mario Rossi", "a@example.com", "raise ValueError"):
            self.assertNotIn(secret, raw)

    def test_long_and_unterminated_exception_values_are_redacted_before_clipping(self):
        for suffix in ('"', ''):
            exception("test.large_error", ValueError('bad payload: "' + 'PRIVATE_SYNTHETIC_VALUE_' * 250 + suffix))
        raw = (self.root / "logs/app.log").read_text()
        self.assertNotIn("PRIVATE_SYNTHETIC_VALUE", raw)
        self.assertEqual(len(self.rows()), 2)

    def test_validation_exception_locations_and_multiword_secrets_are_redacted(self):
        from pydantic import BaseModel, ConfigDict, ValidationError
        class Strict(BaseModel):
            model_config = ConfigDict(extra="forbid")
        try:
            Strict.model_validate({"SyntheticPatientPrivateDetail": "private value"})
        except ValidationError as exc:
            exception("test.validation_error", exc)
        for message in ('password=alpha beta', 'full name: Jane Doe', 'user_report: Unquoted sensitive note', 'bad payload: "alpha\\\"beta"'):
            exception("test.secret_error", ValueError(message))
        raw = (self.root / "logs/app.log").read_text()
        for secret in ("SyntheticPatientPrivateDetail", "private value", "alpha", "beta", "Jane", "Doe", "Unquoted sensitive note"):
            self.assertNotIn(secret, raw)
        self.assertIn("extra_forbidden", raw)

    def test_untrusted_boundary_omits_arbitrary_messages_but_keeps_cause_frames(self):
        try:
            try:
                raise ValueError("An unquoted private name from a third party")
            except ValueError as cause:
                raise RuntimeError("Another private message") from cause
        except RuntimeError as exc:
            exception("test.untrusted_boundary", exc, redact_messages=True)
        details = self.rows()[0]["fields"]["exception"]
        self.assertEqual(details["type"], "RuntimeError")
        self.assertEqual(details["cause"]["type"], "ValueError")
        self.assertTrue(details["frames"])
        self.assertTrue(details["cause"]["frames"])
        self.assertNotIn("private", json.dumps(details))

    def test_span_failure_propagates_original_exception(self):
        failure = ValueError("controlled failure")
        with self.assertRaises(ValueError) as caught:
            with span("test.stage", stage="retrieval"):
                raise failure
        self.assertIs(caught.exception, failure)
        rows = self.rows()
        self.assertEqual([r["event"] for r in rows], ["test.stage.started", "test.stage.failed"])
        self.assertEqual(rows[-1]["level"], "ERROR")
        self.assertGreaterEqual(rows[-1]["fields"]["duration_ms"], 0)

    def test_graph_interrupt_is_pause_not_error(self):
        class GraphInterrupt(BaseException):
            pass
        with self.assertRaises(GraphInterrupt):
            with span("test.node"):
                raise GraphInterrupt()
        self.assertEqual(self.rows()[-1]["event"], "test.node.paused")
        self.assertEqual(self.rows()[-1]["level"], "INFO")

    def test_decorators_preserve_return_signature_and_async_behavior(self):
        @observed("test.sync")
        def function(value):
            return value + 1
        @observed("test.async")
        async def asynchronous(value):
            return value + 2
        self.assertEqual(function(2), 3)
        self.assertEqual(asyncio.run(asynchronous(2)), 4)
        self.assertEqual(function.__name__, "function")
        self.assertEqual(len(self.rows()), 4)

    def test_thread_contexts_do_not_leak_between_requests(self):
        def write(index):
            with log_context(root=self.root, request_id=f"REQ-{index}", session_id=f"S-{index}"):
                for _ in range(10):
                    event("test.thread", sequence=index)
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(write, range(4)))
        rows = self.rows()
        self.assertEqual(len(rows), 40)
        for row in rows:
            self.assertEqual(row["request_id"], "REQ-" + str(row["fields"]["sequence"]))
            self.assertEqual(row["session_id"], "S-" + str(row["fields"]["sequence"]))

    def test_process_rotation_preserves_complete_records_and_correlations(self):
        with patch.dict(os.environ, {"LOCAL_RAG_LOG_MAX_BYTES": "2048", "LOCAL_RAG_LOG_BACKUP_COUNT": "50"}):
            env = child_environment()
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            code = "from local_rag.core.observability import event; import sys; [event('test.process', worker=sys.argv[1], index=i) for i in range(30)]"
            processes = [subprocess.Popen([sys.executable, "-c", code, str(i)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for i in range(3)]
            for process in processes:
                stdout, stderr = process.communicate(timeout=20)
                self.assertEqual(process.returncode, 0, stderr)
        rows = self.rows()
        self.assertEqual(len(rows), 90)
        self.assertEqual(len({(r["fields"]["worker"], r["fields"]["index"]) for r in rows}), 90)
        self.assertTrue(all(r["request_id"] == "REQ-test" for r in rows))
        self.assertTrue((self.root / "logs/app.log.1").exists())

    def test_rotation_retention_is_bounded(self):
        with patch.dict(os.environ, {"LOCAL_RAG_LOG_MAX_BYTES": "512", "LOCAL_RAG_LOG_BACKUP_COUNT": "2"}):
            for index in range(12):
                event("test.rotate", index=index, detail="a" * 200)
        self.assertEqual(len(list((self.root / "logs").glob("app.log*"))), 3)
        self.assertEqual(json.loads((self.root / "logs/app.log").read_text().splitlines()[-1])["fields"]["index"], 11)

    def test_logging_failure_does_not_change_application_outcome(self):
        (self.root / "logs").write_text("not a directory")
        before = logging_health()["write_failures"]
        with span("test.application"):
            value = 42
        self.assertEqual(value, 42)
        self.assertEqual(logging_health()["write_failures"], before + 2)

    def test_unknown_objects_no_repr_and_cyclic_metadata_is_bounded(self):
        class Private:
            def __repr__(self):
                raise AssertionError("must not inspect")
        cyclic = {}
        cyclic["cycle"] = cyclic
        result = sanitize({"data": cyclic, "object": Private(), "finite": float("nan")})
        self.assertEqual(result["object"], "[OBJECT REDACTED]")
        self.assertIn("DEPTH LIMITED", json.dumps(result))
        event("test.sanitize", **result)
        self.assertEqual(len(self.rows()), 1)

    def test_private_identifiers_are_hashed_and_event_names_are_controlled(self):
        with log_context(session_id="person@example.com", request_id="Jane Doe"):
            event("unsafe event person@example.com")
        row = self.rows()[0]
        self.assertTrue(row["request_id"].startswith("redacted-"))
        self.assertTrue(row["session_id"].startswith("redacted-"))
        self.assertEqual(row["event"], "application.event")

    def test_fingerprint_has_no_original_text_and_level_filter_is_configurable(self):
        data = fingerprint("private Italian question")
        self.assertEqual(len(data["sha256"]), 64)
        self.assertEqual(data["characters"], 24)
        with patch.dict(os.environ, {"LOCAL_RAG_LOG_LEVEL": "WARNING"}):
            event("test.hidden", level="DEBUG")
            event("test.visible", level="WARNING")
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.rows()[0]["event"], "test.visible")


if __name__ == "__main__":
    unittest.main()
