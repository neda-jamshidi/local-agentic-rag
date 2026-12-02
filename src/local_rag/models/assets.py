"""Register and verify private local model assets without copying or downloading.

The manifest is generated locally and must remain ignored by Git. It records
content identities, not an assertion that an arbitrary snapshot is trustworthy.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from local_rag.core.artifacts import digest, file_sha256

MODEL_REPOSITORIES = {
    "bge-m3": "BAAI/bge-m3",
    "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
}
_ASSET_SUFFIXES = {".json", ".txt", ".model", ".safetensors", ".bin", ".jinja", ".tiktoken"}
_MANIFEST = Path("config/models.local.json")


def _assets(directory: Path) -> list[Path]:
    return sorted((path for path in directory.rglob("*")
                   if path.is_file() and path.suffix in _ASSET_SUFFIXES
                   and not any(part.startswith(".") for part in path.relative_to(directory).parts)),
                  key=lambda path: path.relative_to(directory).as_posix())


def _required_assets(paths):
    names = {path.as_posix() for path in paths}
    if not {"config.json", "tokenizer_config.json", "tokenizer.json"}.issubset(names):
        raise ValueError("A complete local snapshot needs config.json, tokenizer_config.json and tokenizer.json")
    if not any(name.endswith((".safetensors", ".bin")) for name in names):
        raise ValueError("A complete local snapshot must include its model weights")


def describe_model(directory: Path, repo: str) -> dict:
    if repo not in MODEL_REPOSITORIES.values():
        raise ValueError("Only the configured BGE embedding/reranking repositories are supported")
    directory = Path(directory).expanduser().resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("Select an existing model directory")
    paths = _assets(directory)
    _required_assets([path.relative_to(directory) for path in paths])
    files = [{"path": path.relative_to(directory).as_posix(), "bytes": path.stat().st_size,
              "sha256": file_sha256(path)} for path in paths]
    return {"repo": repo, "local_path": str(directory),
            "revision": "local-sha256-" + digest(files), "files": files,
            "identity_basis": "Locally registered snapshot hashes; not an upstream revision assertion"}


def _read_manifest(root: Path) -> dict:
    path = Path(root) / _MANIFEST
    if not path.is_file():
        raise ValueError("Local model manifest missing. Run scripts/register_models.py with existing model directories first")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1 or not isinstance(data.get("models"), list):
        raise ValueError("Unrecognized local model manifest")
    entries = data["models"]
    if any(not isinstance(entry, dict) for entry in entries):
        raise ValueError("Invalid local model manifest entry")
    repos = [entry.get("repo") for entry in entries]
    if len(set(repos)) != len(repos) or any(repo not in MODEL_REPOSITORIES.values() for repo in repos):
        raise ValueError("Duplicate or unsupported local model registration")
    return data


def registered_model(root: Path, repo: str) -> dict:
    data = _read_manifest(root)
    entry = next((entry for entry in data["models"] if entry["repo"] == repo), None)
    if entry is None:
        raise ValueError(f"Model {repo} has not been registered locally")
    if not isinstance(entry.get("local_path"), str) or not entry["local_path"]:
        raise ValueError("Registered model path is missing")
    directory = Path(entry["local_path"]).expanduser()
    if not directory.is_absolute():
        directory = Path(root) / directory
    directory = directory.resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("Registered model path is not a directory")
    files = entry.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Registered model file list is empty")
    names = []
    for item in files:
        if not isinstance(item, dict) or set(item) != {"path", "bytes", "sha256"}:
            raise ValueError("Invalid registered model file record")
        relative = Path(item["path"]) if isinstance(item.get("path"), str) else Path("/")
        if relative.is_absolute() or ".." in relative.parts or relative.as_posix() in {"", "."}:
            raise ValueError("Registered model file paths must remain relative to their snapshot")
        if type(item.get("bytes")) is not int or item["bytes"] < 0:
            raise ValueError("Invalid registered model file size")
        sha = item.get("sha256")
        if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("Invalid registered model digest")
        names.append(relative.as_posix())
    if len(set(names)) != len(names) or names != sorted(names):
        raise ValueError("Registered model file paths must be unique and sorted")
    _required_assets([Path(name) for name in names])
    if entry.get("revision") != "local-sha256-" + digest(files):
        raise ValueError("Registered model snapshot identity does not match its file manifest")
    if names != [path.relative_to(directory).as_posix() for path in _assets(directory)]:
        raise ValueError("Local model asset inventory changed; explicitly review and re-register it")
    return {**entry, "local_path": str(directory)}


def model_path(root: Path, repo: str) -> Path:
    return Path(registered_model(root, repo)["local_path"])


def verified_identity(root: Path, repo: str, *, verify_weights: bool = True) -> dict:
    entry = registered_model(root, repo)
    directory = Path(entry["local_path"])
    for item in entry["files"]:
        path = directory / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError("Missing or changed local model asset")
        is_weight = path.suffix in {".safetensors", ".bin"}
        if (verify_weights or not is_weight) and file_sha256(path) != item["sha256"]:
            raise ValueError("Local model asset checksum mismatch")
    return {"repo": entry["repo"], "revision": entry["revision"], "files": entry["files"]}


def register_models(root: Path, selections: dict[str, Path], *, update=False) -> Path:
    """Store references to reviewed local snapshots; never change model files."""
    root = Path(root).resolve()
    if not selections or set(selections) - set(MODEL_REPOSITORIES):
        raise ValueError("Select bge-m3 and/or bge-reranker-v2-m3")
    path = root / _MANIFEST
    existing = _read_manifest(root) if path.exists() else {"schema_version": 1, "models": []}
    entries = {entry["repo"]: entry for entry in existing["models"]}
    for name, directory in selections.items():
        repo = MODEL_REPOSITORIES[name]
        fresh = describe_model(directory, repo)
        if repo in entries and entries[repo] != fresh and not update:
            raise ValueError("An existing registration differs; use --update only after reviewing the new local snapshot")
        entries[repo] = fresh
    data = {"schema_version": 1, "models": [entries[key] for key in sorted(entries)]}
    if existing == data and path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".models.local-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        # Registration is an explicit single-user setup action, not an API write.
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()
    return path
