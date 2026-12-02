"""Publication checks use only temporary synthetic source/data fixtures."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.check_public_repo import audit, git_index_files, inspect_file


class PublicRepositoryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, name, text="safe source\n"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def test_code_and_reviewed_configuration_templates_are_allowed(self):
        for path in ("src/local_rag/app.py", "README.md", "pyproject.toml", "requirements.lock.txt", ".gitignore", ".env.example", "config/hybrid.json", "config/corpus.example.json"):
            self.write(path, "{}" if path.endswith(".json") else "safe source\n")
        self.assertTrue(audit(self.root)["passed"])

    def test_data_models_databases_logs_and_private_config_are_rejected(self):
        for path in ("data/source.txt", "artifacts/result.json", "logs/app.log", "private.sqlite3", "document.pdf", "model.safetensors", "predictions.jsonl", ".env", ".streamlit/secrets.toml", "config/corpus.json", "random.json"):
            self.assertTrue(inspect_file(path, b"synthetic"), path)

    def test_custom_terms_home_paths_credentials_and_real_addresses_are_rejected(self):
        home = "/" + "Users" + "/synthetic-person/private"
        secret = "gh" + "p_" + "A" * 36
        for value in (home, secret, "nobody@" + "nonexample-domain.org"):
            self.assertTrue(inspect_file("README.md", value.encode()), value)
        self.assertFalse(inspect_file("README.md", b"support@example.test"))
        self.assertFalse(inspect_file("README.md", b"InternalOnlyMarker"))
        finding = inspect_file("README.md", b"InternalOnlyMarker", forbidden_terms=("internalonlymarker",))[0]
        self.assertEqual(finding.reason, "custom forbidden term")
        self.assertNotIn("InternalOnlyMarker", str(finding))
        self.write("README.md", "InternalOnlyMarker")
        self.assertFalse(audit(self.root, forbidden_terms=("internalonlymarker",))["passed"])

    def test_binary_symlink_and_unsupported_files_are_rejected(self):
        self.assertTrue(inspect_file("module.py", b"\x00\xff"))
        self.assertTrue(inspect_file("module.py", b"outside", mode="120000"))
        self.assertTrue(inspect_file("unknown.exe", b"anything"))
        self.write("README.md")
        (self.root / "linked.py").symlink_to(self.root / "README.md")
        self.assertFalse(audit(self.root)["passed"])

    def test_findings_report_location_not_secret_contents(self):
        secret = "gh" + "p_" + "A" * 36
        result = inspect_file("app.py", ("ok\n" + secret).encode())[0].as_dict()
        self.assertEqual(result["line"], 2)
        self.assertNotIn(secret, str(result))

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.root), *args], check=True, capture_output=True)

    def test_git_index_is_checked_even_if_working_tree_hides_staged_private_content(self):
        self.git("init", "-q")
        self.write("README.md", "/" + "Users" + "/synthetic-person/private\n")
        self.git("add", "README.md")
        self.write("README.md", "clean replacement not staged\n")
        result = audit(self.root)
        self.assertEqual(result["scope"], "git_index")
        self.assertFalse(result["passed"])
        self.git("add", "README.md")
        self.assertTrue(audit(self.root)["passed"])

    def test_ignored_local_data_is_not_confused_with_files_staged_for_publication(self):
        self.git("init", "-q")
        self.write(".gitignore", "data/\n")
        self.write("README.md")
        self.git("add", ".gitignore", "README.md")
        self.write("data/private.txt", "synthetic private data")
        self.assertTrue(audit(self.root)["passed"])
        self.assertFalse(audit(self.root, filesystem=True)["passed"])

    def test_private_index_paths_are_rejected_without_loading_their_bytes(self):
        listing = b"100644 " + b"a" * 40 + b" 0\tdata/private.pdf\x00"
        with patch("scripts.check_public_repo._git", return_value=listing) as command:
            files = list(git_index_files(self.root))
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0][1], b"")
        self.assertEqual(command.call_count, 1)
        self.assertTrue(inspect_file(*files[0][:2]))

    def test_empty_export_is_not_reported_as_a_successful_release(self):
        self.assertFalse(audit(self.root)["passed"])


if __name__ == "__main__":
    unittest.main()
