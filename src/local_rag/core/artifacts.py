from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value, *, immutable=False):
    """Atomic local JSON; immutable artifacts cannot silently change on reruns."""
    path = Path(path)
    if immutable and path.exists():
        if canonical(read_json(path)) != canonical(value):
            raise ValueError(f"Immutable artifact differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def configure_offline(root: Path):
    for key, value in {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "TOKENIZERS_PARALLELISM": "false", "PYTORCH_ENABLE_MPS_FALLBACK": "0",
        "ANONYMIZED_TELEMETRY": "False", "DO_NOT_TRACK": "1",
        "HF_HOME": str(root / ".cache/huggingface"),
        "SENTENCE_TRANSFORMERS_HOME": str(root / ".cache/sentence-transformers"),
        "TORCH_HOME": str(root / ".cache/torch"),
        "XDG_CACHE_HOME": str(root / ".cache"),
        "MPLCONFIGDIR": str(root / ".cache/matplotlib"),
    }.items():
        os.environ[key] = value
