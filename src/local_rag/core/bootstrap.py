"""Create only local, ignored workspace metadata; never download or seed sources."""
from __future__ import annotations

import json
from pathlib import Path


EMPTY_GENERATION = "unconfigured"


def ensure_workspace(root: Path) -> None:
    """An empty clone can open the UI without documents, indexes or models."""
    root = Path(root).resolve()
    defaults = {
        "config/corpus.json": {"documents": []},
        "config/references.json": {"registry_id": "local-reviewed-references-v1", "reviewed_versions": {},
                                   "units": {}, "edges": [], "catalog_mappings": []},
    }
    for relative, value in defaults.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(value, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
        except FileExistsError:
            pass  # Existing authority/configuration decisions are never overwritten.


def initial_index_config(root: Path) -> dict:
    """Use explicitly registered local embedding assets for a first upload."""
    import platform
    from local_rag.core.artifacts import file_sha256
    from local_rag.models.embedding import model_identity
    from local_rag.retrieval.lexical import TOKENIZER_ID
    root = Path(root)
    return {"pipeline_version": "admin-intake-v1", "manifest": {"documents": []},
            "max_tokens": 256, "overlap_tokens": 40, "embedding_model": model_identity(root),
            "embedding_dimension": 1024, "embedding_dtype": "float16", "embedding_device": "mps",
            "normalization": True, "lexical_tokenizer": TOKENIZER_ID,
            "dependency_lock_sha256": file_sha256(root / "requirements.lock.txt"),
            "python": platform.python_version(), "architecture": platform.machine()}
