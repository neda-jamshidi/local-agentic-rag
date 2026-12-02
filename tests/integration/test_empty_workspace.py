"""Fresh-clone behavior with generated fixtures, temporary stores and no models."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from fastapi.testclient import TestClient
from local_rag.agentic.api import create_app
from local_rag.agentic.evidence import current_evidence, assess_work_order, build_catalog
from local_rag.core.bootstrap import ensure_workspace
from local_rag.document_admin.service import DocumentAdmin, AdminError
from local_rag.pipeline import registry_for
from local_rag.retrieval.service import RetrievalSnapshot
from local_rag.storage.registry import RegistryError
from local_rag.ui.client import BackendClient


class WordTokenizer:
    def count(self, text):
        return len(text.split()) + 2


class FixtureEncoder:
    metrics = {"test_double": True}

    def __enter__(self):
        return self
    def __exit__(self, *_):
        pass
    def encode(self, texts):
        vectors = np.zeros((len(texts), 1024), dtype=np.float32)
        vectors[:, 0] = 1.0
        return vectors


def generated_docx(text="The fictional blue indicator identifies the sample status."):
    """Produce a tiny original test document in memory; no document is committed."""
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    parts = {"[Content_Types].xml": '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
             "word/document.xml": f'<w:document xmlns:w="{ns}"><w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>'}
    target = io.BytesIO()
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in parts.items():
            archive.writestr(name, value)
    return target.getvalue()



def generated_pdf():
    """Produce one synthetic PDF page without a bundled document or PDF library."""
    commands = b"BT /F1 12 Tf 40 750 Td (The fictional blue indicator identifies the sample status.) Tj ET\n"
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
               b"<< /Length " + str(len(commands)).encode() + b" >>\nstream\n" + commands + b"endstream"]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, item in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode() + item + b"\nendobj\n")
    start = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
    return bytes(output)


def fixture_index_config(root):
    return {"pipeline_version": "test-fixture", "manifest": {"documents": []}, "max_tokens": 256,
            "overlap_tokens": 40, "embedding_model": {"repo": "test/no-model", "revision": "fixture", "files": []},
            "embedding_dimension": 1024, "embedding_dtype": "float32", "embedding_device": "cpu",
            "normalization": True, "lexical_tokenizer": "test-fixture"}


class EmptyWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.admin = DocumentAdmin(self.root, start_jobs=False)
        self.addCleanup(self.admin.close)

    def upload(self, **changes):
        payload = {"filename": "fictional-guide.docx", "content_base64": base64.b64encode(generated_docx()).decode(),
                   "title": "Fictional test guide", "revision": "1", "language": "en", "scope": "sample"}
        return self.admin.upload({**payload, **changes})

    def ready(self):
        job = self.upload()
        with patch("local_rag.core.bootstrap.initial_index_config", side_effect=fixture_index_config):
            result = self.admin.process(job["job_id"], tokenizer=WordTokenizer(), encoder_factory=FixtureEncoder)
        self.assertEqual(result["status"], "ready", result)
        return result

    def test_workspace_bootstrap_is_empty_and_never_overwrites_private_config(self):
        path = self.root / "config/references.json"
        self.assertEqual(json.loads(path.read_text())["reviewed_versions"], {})
        original = path.read_bytes()
        ensure_workspace(self.root)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(build_catalog(self.root), [])
        self.assertFalse(current_evidence(self.root)["corpus_ready"])
        self.assertEqual(self.admin.documents()["documents"], [])

    def test_empty_api_and_document_question_work_without_any_model(self):
        app = create_app(self.root, document_admin=self.admin)
        with TestClient(app) as http:
            with patch("local_rag.model_validation.run_model_rag", side_effect=AssertionError("model must not run")):
                health = http.get("/health")
                self.assertEqual(health.status_code, 200)
                self.assertFalse(health.json()["corpus_ready"])
                answer = http.post("/chat", json={"session_id": "empty-test", "message": "What information is available?", "intent": "document_qa", "use_qwen": True})
            self.assertEqual(answer.status_code, 200, answer.text)
            result = answer.json()
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["answer"]["status"], "abstained")
            self.assertFalse(result["answer"]["generated"])
            self.assertEqual(result["answer"]["citations"], [])
            self.assertEqual(http.get("/admin/documents").json()["documents"], [])

    def test_empty_inventory_reports_no_matches_not_fabricated_stock(self):
        app = create_app(self.root, document_admin=self.admin)
        with TestClient(app) as http:
            result = http.get("/mock/inventory/parts", params={"query": "fictional-part"}).json()
            self.assertEqual(result["status"], "no_matches")
            self.assertEqual(result["parts"], [])
            self.assertTrue(result["simulation"])

    def test_no_corpus_blocks_proposals_without_relaxing_evidence_rules(self):
        result = assess_work_order(self.root, {"title": "Fictional observation", "user_report": "Needs human review", "evidence_dependent": False})
        self.assertFalse(result["allowed"])
        self.assertEqual(result["basis"], "missing_corpus")
        self.assertEqual(result["citations"], [])

    def test_first_upload_can_queue_without_models_or_existing_corpus(self):
        job = self.upload()
        self.assertEqual(job["status"], "queued")
        self.assertIsNone(self.admin._raw_job(job["job_id"])["base_generation_id"])
        self.assertIsNone(registry_for(self.root).get_active_generation())

    def test_missing_models_fail_processing_and_leave_empty_corpus_unchanged(self):
        job = self.upload()
        result = self.admin.process(job["job_id"])
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(registry_for(self.root).get_active_generation())
        self.assertFalse(current_evidence(self.root)["corpus_ready"])
        retried = self.admin.retry(job["job_id"])
        self.assertEqual(retried["status"], "queued")

    def test_first_upload_builds_both_indexes_and_requires_explicit_activation(self):
        ready = self.ready()
        self.assertIsNone(registry_for(self.root).get_active_generation())
        with self.assertRaises(AdminError):
            self.admin.activate(ready["job_id"], acknowledge_warnings=False)
        active = self.admin.activate(ready["job_id"], acknowledge_warnings=True)
        self.assertEqual(active["status"], "active")
        identity = current_evidence(self.root)
        self.assertTrue(identity["corpus_ready"])
        self.assertFalse(identity["original_review_current"])
        self.assertFalse(identity["catalog_review_current"])
        self.assertEqual(build_catalog(self.root), [])
        snapshot = RetrievalSnapshot(registry_for(self.root))
        result = snapshot.retrieve("fictional blue indicator", method="lexical", top_k=3)
        self.assertTrue(result["results"])
        self.assertTrue(all(row["document_id"] == ready["document_id"] for row in result["results"]))

    def test_first_pdf_upload_keeps_physical_page_provenance(self):
        job = self.upload(filename="fictional-guide.pdf", content_base64=base64.b64encode(generated_pdf()).decode())
        with patch("local_rag.core.bootstrap.initial_index_config", side_effect=fixture_index_config):
            result = self.admin.process(job["job_id"], tokenizer=WordTokenizer(), encoder_factory=FixtureEncoder)
        self.assertEqual(result["status"], "ready", result)
        self.admin.activate(job["job_id"], acknowledge_warnings=True)
        snapshot = RetrievalSnapshot(registry_for(self.root))
        self.assertTrue(snapshot.chunks)
        self.assertTrue(all(chunk["pages"] == [1] for chunk in snapshot.chunks))
        self.assertTrue(current_evidence(self.root)["corpus_ready"])

    def test_first_publication_compare_and_swap_rejects_an_existing_active_corpus(self):
        ready = self.ready()
        self.admin.activate(ready["job_id"], acknowledge_warnings=True)
        registry = registry_for(self.root)
        with self.assertRaises(RegistryError):
            registry.publish_generation(ready["generation_id"], decision="test stale first publication", expect_no_active_generation=True)

    def test_streamlit_ui_renders_empty_workspace_and_admin_page(self):
        from streamlit.testing.v1 import AppTest
        app = create_app(self.root, document_admin=self.admin)
        with TestClient(app) as http:
            with patch("local_rag.ui.app.BackendClient", side_effect=lambda *a, **k: BackendClient(client=http)):
                ui = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "scripts/dashboard.py"), default_timeout=15).run()
                self.assertEqual(len(ui.exception), 0)
                self.assertTrue(any("Workspace vuoto" in row.value for row in ui.info))
                self.assertTrue(any("LOCAL<span> RAG</span>" in row.value for row in ui.markdown))
                menu = next(row for row in ui.radio if "Gestione documenti (Admin)" in row.options)
                menu.set_value("Gestione documenti (Admin)").run()
                self.assertEqual(len(ui.exception), 0)
                self.assertTrue(any("Nessun documento registrato" in row.value for row in ui.info))

    def test_health_contract_can_be_read_by_the_existing_ui_client(self):
        app = create_app(self.root, document_admin=self.admin)
        with TestClient(app) as http:
            client = BackendClient(client=http)
            self.assertFalse(client.health()["corpus_ready"])
            self.assertEqual(client.admin_documents()["documents"], [])


if __name__ == "__main__":
    unittest.main()
