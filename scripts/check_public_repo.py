#!/usr/bin/env python3
"""Check the files being shared, without loading the application or models.

In a Git repository, inspect the actual index blobs (what a commit would contain).
Outside Git, inspect the complete export directory. The checker deliberately
fails on local data, generated artifacts, unreviewed binary assets, symlinks, personal home
paths, optional confidential terms and common credential signatures. It is an additional
release check, not a general-purpose secret or personal-data classifier.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


MAX_BYTES = 2 * 1024 * 1024
REVIEWED_SCREENSHOT_PATH = "docs/interface.png"
REVIEWED_SCREENSHOT_SHA256 = "ba98265069ba7f5d6aaeb60004d767a1e3859c9052d0e296b7507d9fdd849203"
PRIVATE_DIRS = {"data", "artifacts", "logs", ".cache", ".venv", "venv",
                "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
                "node_modules", "build", "dist", "uploads", "predictions"}
PRIVATE_SUFFIXES = {".pdf", ".docx", ".doc", ".sqlite", ".sqlite3", ".db", ".jsonl",
                    ".csv", ".tsv", ".parquet", ".pkl", ".pickle", ".bin", ".safetensors",
                    ".gguf", ".pt", ".pth", ".pem", ".key", ".p12", ".pfx",
                    ".zip", ".tar", ".gz", ".log", ".pyc"}
CODE_SUFFIXES = {".py", ".md", ".toml", ".in", ".txt", ".yaml", ".yml", ".sh"}
DOTFILES = {".gitignore", ".gitattributes", ".editorconfig", ".dockerignore", ".env.example"}
ALLOWED_JSON = {"config/hybrid.json", "config/corpus.example.json",
                "config/references.example.json", "config/models.example.json"}
ROOT_NAMES = {"LICENSE", "Dockerfile", "Makefile"}
PERSONAL_HOME = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+(?:/|\b)")
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
CREDENTIALS = (
    re.compile(r"\bAKIA[A-Z0-9]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{40,}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)


@dataclass(frozen=True)
class Finding:
    path: str
    reason: str
    line: int | None = None

    def as_dict(self):
        return {key: value for key, value in vars(self).items() if value is not None}


def _allowed_path(relative: str) -> str | None:
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts:
        return "path must be relative to the repository"
    lowered = {part.lower() for part in path.parts}
    if lowered & PRIVATE_DIRS or (path.parts and path.parts[0].lower() == "models"):
        return "private or generated directory"
    if path.name.startswith(".env") and path.name != ".env.example":
        return "environment file may contain secrets"
    if path.name.lower() in {"secrets.toml", "credentials", "id_rsa", "id_ed25519", ".ds_store"}:
        return "private credentials or local metadata"
    if path.suffix.lower() in PRIVATE_SUFFIXES:
        return "data, binary, model or generated file"
    if path.suffix.lower() == ".json":
        return None if relative in ALLOWED_JSON else "only reviewed configuration templates may be JSON"
    if relative == REVIEWED_SCREENSHOT_PATH:
        return None
    if path.suffix.lower() in CODE_SUFFIXES or path.name in DOTFILES or path.name in ROOT_NAMES:
        return None
    return "file type is outside the public source allowlist"


def inspect_file(relative: str, data: bytes, *, mode: str = "100644", forbidden_terms=()) -> list[Finding]:
    findings = []
    reason = _allowed_path(relative)
    if reason:
        return [Finding(relative, reason)]
    if mode == "120000":
        return [Finding(relative, "symlinks are not allowed in the public export")]
    if mode == "160000":
        return [Finding(relative, "submodules require a separate publication review")]
    if len(data) > MAX_BYTES:
        return [Finding(relative, "file exceeds the source-only size limit")]
    if relative == REVIEWED_SCREENSHOT_PATH:
        if hashlib.sha256(data).hexdigest() != REVIEWED_SCREENSHOT_SHA256:
            return [Finding(relative, "screenshot differs from the reviewed image")]
        return []
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return [Finding(relative, "file is not UTF-8 source text")]
    if "\x00" in text:
        return [Finding(relative, "binary content is not allowed")]
    for number, line in enumerate(text.splitlines(), 1):
        if any(term.casefold() in line.casefold() for term in forbidden_terms if isinstance(term, str) and term):
            findings.append(Finding(relative, "custom forbidden term", number))
        if PERSONAL_HOME.search(line):
            findings.append(Finding(relative, "personal absolute home path", number))
        if any(pattern.search(line) for pattern in CREDENTIALS):
            findings.append(Finding(relative, "possible credential or private key", number))
        for match in EMAIL.finditer(line):
            domain = match.group(1).lower()
            if domain not in {"example.com", "example.org", "example.net"} and not domain.endswith((".test", ".invalid", ".example")):
                findings.append(Finding(relative, "non-example email address", number))
    return findings


def _git(root: Path, *arguments: str) -> bytes:
    process = subprocess.run(["git", "-C", str(root), *arguments], capture_output=True, check=False)
    if process.returncode:
        raise ValueError("Git index could not be inspected")
    return process.stdout


def git_index_files(root: Path):
    """Read staged/index bytes, not a potentially different working-tree file."""
    entries = _git(root, "ls-files", "--stage", "-z").split(b"\x00")
    for entry in entries:
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        mode, digest, stage = metadata.decode("ascii").split()
        relative = raw_path.decode("utf-8")
        if stage != "0":
            raise ValueError("Resolve merge conflicts before checking the export")
        if mode in {"120000", "160000"} or _allowed_path(relative):
            # Reject private paths without reading customer content/model bytes.
            yield relative, b"", mode
        elif int(_git(root, "cat-file", "-s", digest).strip()) > MAX_BYTES:
            yield relative, b"x" * (MAX_BYTES + 1), mode
        else:
            yield relative, _git(root, "cat-file", "blob", digest), mode


def filesystem_files(root: Path):
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if ".git" in relative.parts:
            continue
        if path.is_symlink():
            yield relative.as_posix(), b"", "120000"
        elif path.is_file():
            if _allowed_path(relative.as_posix()):
                yield relative.as_posix(), b"", "100644"
            elif path.stat().st_size > MAX_BYTES:
                yield relative.as_posix(), b"x" * (MAX_BYTES + 1), "100644"
            else:
                yield relative.as_posix(), path.read_bytes(), "100644"


def audit(root: Path, *, filesystem=False, forbidden_terms=()) -> dict:
    root = root.resolve(strict=True)
    use_git = not filesystem and (root / ".git").exists()
    findings, count = [], 0
    iterator = git_index_files(root) if use_git else filesystem_files(root)
    for relative, data, mode in iterator:
        count += 1
        findings.extend(inspect_file(relative, data, mode=mode, forbidden_terms=forbidden_terms))
    if not count:
        findings.append(Finding(".", "no public files found; stage the intended files first"))
    return {"passed": not findings, "scope": "git_index" if use_git else "filesystem",
            "files_checked": count, "findings": [finding.as_dict() for finding in findings],
            "note": "Checks intended source files only; not a general secret/PII detector or authorization to publish third-party content."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--filesystem", action="store_true", help="Inspect all files, including ignored local data; use for a clean release directory")
    parser.add_argument("--forbidden-term", action="append", default=[], help="Additional confidential term to reject; repeat as needed. Matched values are never printed.")
    args = parser.parse_args(argv)
    if any(not term.strip() for term in args.forbidden_term):
        parser.error("Forbidden terms must not be empty")
    try:
        result = audit(args.root, filesystem=args.filesystem, forbidden_terms=args.forbidden_term)
    except (OSError, ValueError, UnicodeError) as exc:
        print(json.dumps({"passed": False, "error": type(exc).__name__, "message": "Unable to finish repository inspection"}))
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
