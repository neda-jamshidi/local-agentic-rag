"""Execute the public model pipeline using synthetic sources and model doubles.

Worker transport is bridged in-process so these tests need no LM Studio, model
files, downloads or external processes. Real expansion, evidence construction,
candidate checks, fallback checks and artifact writing still execute.
"""
from __future__ import annotations

import base64
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from local_rag.core.artifacts import read_json, write_json
from local_rag.document_admin.service import DocumentAdmin
from local_rag.model_validation import run_model_rag
from local_rag.pipeline import registry_for
from local_rag.retrieval.service import RetrievalSnapshot
from tests.integration.test_empty_workspace import FixtureEncoder, WordTokenizer, fixture_index_config, generated_docx


class FixtureChatTokenizer:
    metrics = {"test_double": True}
    identity = {"test_double": True}

    def __init__(self, *_):
        pass

    def count_chat(self, messages):
        return sum(len(message["content"].split()) for message in messages) + 10


class FixtureChatModel:
    calls = []
    response = {"answer_it": "L'indicatore blu identifica lo stato del campione.", "evidence_ids": ["C1"]}

    def __init__(self, *_):
        self.metrics = {"test_double": True, "model": "synthetic-chat"}
        self.loaded = self.load_attempted = False
        self.last_request_observation = None

    def __enter__(self):
        self.loaded = self.load_attempted = True
        return self

    def __exit__(self, *_):
        self.loaded = False
        self.metrics["after_unload"] = {"loaded_instances": []}

    def complete(self, messages, schema, **options):
        self.calls.append({"messages": messages, "schema": schema, **options})
        return {"content": json.dumps(self.response), "finish_reason": "stop"}


class ModelRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.admin = DocumentAdmin(self.root, start_jobs=False)
        self.addCleanup(self.admin.close)
        job = self.admin.upload({"filename": "fictional-guide.docx", "content_base64": base64.b64encode(generated_docx()).decode(), "title": "Fictional test guide", "revision": "1", "language": "en", "scope": "sample"})
        with patch("local_rag.core.bootstrap.initial_index_config", side_effect=fixture_index_config):
            ready = self.admin.process(job["job_id"], tokenizer=WordTokenizer(), encoder_factory=FixtureEncoder)
        self.assertEqual(ready["status"], "ready", ready)
        self.admin.activate(job["job_id"], acknowledge_warnings=True)
        export_root = Path(__file__).resolve().parents[2]
        shutil.copyfile(export_root / "config/hybrid.json", self.root / "config/hybrid.json")
        (self.root / "requirements.lock.txt").write_text("# Synthetic runtime test; no dependency installation\n")
        self.stages = []
        FixtureChatModel.calls = []

    def transport(self, command, **_):
        """Use actual generation worker main, with only transport/model doubles."""
        source = Path(command[command.index("--input") + 1])
        destination = Path(command[command.index("--output") + 1])
        script = Path(command[1]).name
        if script == "rag_observed_worker.py":
            self.assertEqual(command[2], "retrieve")
            self.stages.append("retrieve")
            payload = read_json(source)
            snapshot = RetrievalSnapshot(registry_for(self.root), generation_id=payload["generation_id"])
            rows = snapshot.retrieve(payload["question"], method="lexical")["results"]
            write_json(destination, {"status": "ok", "retrieval": {"generation_id": snapshot.generation_id, "mode": "hybrid_rrf", "rrf": rows, "optimization": {"test_double": True}}}, immutable=True)
            return subprocess.CompletedProcess(command, 0, stdout="synthetic retrieval transport", stderr="")
        self.assertEqual(script, "model_validation_worker.py")
        self.stages.append("generate")
        from scripts import model_validation_worker
        stdout = io.StringIO()
        with patch.object(model_validation_worker, "ROOT", self.root), patch("sys.argv", command[1:]), redirect_stdout(stdout):
            code = model_validation_worker.main()
        return subprocess.CompletedProcess(command, code, stdout=stdout.getvalue(), stderr="")

    def execute(self, *, extractive_only=False, question="What identifies the fictional sample status?"):
        output = self.root / "run"
        with patch("local_rag.model_validation.subprocess.run", side_effect=self.transport), patch("local_rag.models.comparison.ConfiguredTokenizer", FixtureChatTokenizer), patch("local_rag.models.comparison.ConfiguredQwen", FixtureChatModel), patch("local_rag.core.resources.backend_rss", return_value=[]):
            result = run_model_rag(self.root, question, output, extractive_only=extractive_only)
        self.assertEqual(result["status"], "complete", result.get("error"))
        self.assertEqual(self.stages, ["retrieve", "generate"])
        self.assertTrue((output / "model-selection.json").is_file())
        return result, read_json(output / "generate-output.json")

    def test_extractive_only_runs_actual_generation_worker_without_loading_chat(self):
        result, generated = self.execute(extractive_only=True)
        self.assertEqual(FixtureChatModel.calls, [])
        self.assertIn("extractive-only", generated["generation_skipped"])
        self.assertFalse(result["answer"]["generated"])
        self.assertTrue(result["answer"]["citations"])
        self.assertIsNone(generated["generation_error"])
        self.assertIsNone(generated["model_metrics"])

    def test_chat_candidate_retains_verified_fallback_and_records_resources(self):
        result, generated = self.execute()
        self.assertEqual(len(FixtureChatModel.calls), 1)
        self.assertIsNone(generated["generation_error"])
        self.assertTrue(generated["candidate_validation"]["citation_valid"])
        self.assertTrue(generated["candidate_validation"]["mechanical_passed"])
        self.assertTrue(generated["candidate_validation"]["safety"]["passed"])
        self.assertIsNotNone(generated["candidate_audit"])
        self.assertFalse(generated["same_model_judge_used"])
        self.assertFalse(result["answer"]["generated"])
        self.assertTrue(result["answer"]["candidate_review_pending"])
        metrics = generated["model_metrics"]
        self.assertEqual(metrics["after_unload"]["loaded_instances"], [])
        self.assertGreaterEqual(metrics["sampled_lm_host_rss"]["samples"], 2)

    def test_unreviewed_procedural_question_skips_model_and_remains_blocked(self):
        result, generated = self.execute(question="Come devo aprire il riparo della fictional sample?")
        self.assertEqual(FixtureChatModel.calls, [])
        self.assertIsNotNone(generated["generation_skipped"])
        self.assertFalse(result["answer"]["generated"])
        self.assertEqual(result["answer"]["status"], "abstained")

    def test_legacy_compact_worker_extractive_path_has_no_harness_dependency(self):
        _, _ = self.execute(extractive_only=True)
        from scripts import rag_optimized_worker
        payload = read_json(self.root / "run/generate-input.json")
        with patch.object(rag_optimized_worker, "ROOT", self.root):
            generated = rag_optimized_worker.generate(payload)
        self.assertIsNone(generated["generation_error"])
        self.assertFalse(generated["answer"]["generated"])
        self.assertTrue(generated["answer"]["citations"])


if __name__ == "__main__":
    unittest.main()
