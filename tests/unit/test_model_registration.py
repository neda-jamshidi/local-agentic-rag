"""Private local model registration; tiny synthetic files, no model loading."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from local_rag.core.artifacts import file_sha256
from local_rag.models.assets import register_models, registered_model, model_path, verified_identity
from local_rag.models.embedding import model_identity
from local_rag.models.reranker import reranker_identity
from scripts.register_models import main


class ModelRegistrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.area = Path(self.temp.name).resolve()
        self.root = self.area / "public-project"
        self.root.mkdir()
        self.models = self.area / "private-local-models"
        self.models.mkdir()

    def snapshot(self, name="embedding"):
        folder = self.models / name
        folder.mkdir()
        for name, value in (("config.json", {"model_type": "synthetic-test"}),
                            ("tokenizer_config.json", {}), ("tokenizer.json", {})):
            (folder / name).write_text(json.dumps(value))
        (folder / "model.safetensors").write_bytes(b"not-real-model-weights")
        return folder

    def register(self):
        source = self.snapshot()
        register_models(self.root, {"bge-m3": source})
        return source

    def test_registration_references_existing_assets_without_copying(self):
        source = self.snapshot()
        before = {p.name: file_sha256(p) for p in source.iterdir()}
        manifest = register_models(self.root, {"bge-m3": source})
        entry = registered_model(self.root, "BAAI/bge-m3")
        self.assertEqual(Path(entry["local_path"]), source)
        self.assertEqual(model_path(self.root, "BAAI/bge-m3"), source)
        self.assertEqual({p.name: file_sha256(p) for p in source.iterdir()}, before)
        self.assertFalse((self.root / "data/models").exists())
        self.assertEqual(manifest.stat().st_mode & 0o777, 0o600)
        self.assertTrue(entry["revision"].startswith("local-sha256-"))

    def test_existing_identical_registration_is_idempotent(self):
        source = self.register()
        path = self.root / "config/models.local.json"
        before = path.read_bytes(), path.stat().st_mtime_ns
        register_models(self.root, {"bge-m3": source})
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)

    def test_changed_registration_requires_explicit_update(self):
        source = self.register()
        path = self.root / "config/models.local.json"
        before = path.read_bytes()
        (source / "model.safetensors").write_bytes(b"changed-local-weights")
        with self.assertRaisesRegex(ValueError, "--update"):
            register_models(self.root, {"bge-m3": source})
        self.assertEqual(path.read_bytes(), before)
        register_models(self.root, {"bge-m3": source}, update=True)
        self.assertNotEqual(path.read_bytes(), before)
        verified_identity(self.root, "BAAI/bge-m3")

    def test_same_size_weight_change_fails_before_index_identity(self):
        source = self.register()
        weights = source / "model.safetensors"
        weights.write_bytes(b"x" * weights.stat().st_size)
        with self.assertRaisesRegex(ValueError, "checksum"):
            model_identity(self.root)

    def test_tokenizer_mutation_is_checked_even_without_weight_verification(self):
        source = self.register()
        (source / "tokenizer.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verified_identity(self.root, "BAAI/bge-m3", verify_weights=False)

    def test_added_or_missing_loadable_files_fail_closed(self):
        source = self.register()
        extra = source / "extra_config.json"
        extra.write_text("{}")
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            model_identity(self.root)
        extra.unlink()
        (source / "tokenizer.json").unlink()
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            model_identity(self.root)

    def test_missing_manifest_and_optional_reranker_are_actionable(self):
        with self.assertRaisesRegex(ValueError, "register_models.py"):
            model_identity(self.root)
        self.register()
        with self.assertRaisesRegex(ValueError, "not been registered"):
            reranker_identity(self.root)

    def test_registering_reranker_preserves_embedding_registration(self):
        self.register()
        before = model_identity(self.root)
        register_models(self.root, {"bge-reranker-v2-m3": self.snapshot("reranker")})
        self.assertEqual(model_identity(self.root), before)
        self.assertEqual(reranker_identity(self.root)["repo"], "BAAI/bge-reranker-v2-m3")

    def test_incomplete_snapshot_and_unsupported_model_are_rejected(self):
        source = self.snapshot()
        (source / "model.safetensors").unlink()
        with self.assertRaisesRegex(ValueError, "weights"):
            register_models(self.root, {"bge-m3": source})
        with self.assertRaisesRegex(ValueError, "Select"):
            register_models(self.root, {"unconfigured": source})
        self.assertFalse((self.root / "config/models.local.json").exists())

    def test_manifest_path_escape_and_duplicate_registration_fail_closed(self):
        self.register()
        path = self.root / "config/models.local.json"
        value = json.loads(path.read_text())
        value["models"][0]["files"][0]["path"] = "../outside.json"
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "relative"):
            model_identity(self.root)
        value["models"].append(value["models"][0])
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            model_identity(self.root)

    def test_cli_register_and_check_do_not_load_models_or_contact_network(self):
        source = self.snapshot()
        with patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("network forbidden")):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                code = main(["--root", str(self.root), "--bge-m3", str(source), "--check"])
        self.assertEqual(code, 0)
        self.assertIn("Verified local asset hashes", output.getvalue())
        with contextlib.redirect_stderr(io.StringIO()):
            (source / "tokenizer.json").unlink()
            self.assertEqual(main(["--root", str(self.root), "--check"]), 1)


if __name__ == "__main__":
    unittest.main()
