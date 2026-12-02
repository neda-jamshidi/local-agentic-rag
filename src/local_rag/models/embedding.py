from __future__ import annotations

import fcntl
import gc
import json
from pathlib import Path
import resource
import time
import urllib.request

from local_rag.core.artifacts import configure_offline
from local_rag.models.assets import model_path as registered_model_path, verified_identity


class LocalTokenizer:
    """Use the exact local BGE tokenizer, including special tokens, without truncation."""

    def __init__(self, model_path: Path, root: Path):
        configure_offline(root)
        from transformers import AutoTokenizer
        if Path(model_path).name == "bge-m3":
            verified_identity(root, "BAAI/bge-m3", verify_weights=False)
            model_path = registered_model_path(root, "BAAI/bge-m3")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path.resolve(strict=True)), local_files_only=True, trust_remote_code=False
        )

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=True, truncation=False))


def model_identity(root: Path, *, verify_weights=False) -> dict:
    # Keep the keyword for caller compatibility; model identities always verify
    # every registered file, including weights, before indexing/retrieval.
    return verified_identity(root, "BAAI/bge-m3", verify_weights=True)


def assert_lm_studio_unloaded(base_url="http://127.0.0.1:1234") -> dict:
    """Fail closed if the local API cannot verify model state; never load or unload it."""
    if base_url != "http://127.0.0.1:1234":
        raise ValueError("Only the configured loopback LM Studio endpoint is permitted")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(base_url + "/api/v1/models", timeout=5) as response:
            state = json.load(response)
    except Exception as exc:
        raise RuntimeError("Cannot verify LM Studio model state. Make its local API reachable with all models unloaded before BGE inference.") from exc
    if not isinstance(state.get("models"), list):
        raise RuntimeError("LM Studio returned an unrecognized model-state response")
    if any(not isinstance(m.get("loaded_instances"), list) for m in state["models"]):
        raise RuntimeError("LM Studio model records do not expose loaded instance state")
    loaded = [m.get("key") for m in state["models"] if m.get("loaded_instances")]
    if loaded:
        raise RuntimeError(f"Unload LM Studio models before BGE inference: {loaded}")
    return {"loaded_instances": [], "endpoint": base_url}


class BGEEmbedder:
    dimension = 1024

    def __init__(self, root: Path, *, max_tokens=256, device="mps"):
        self.root, self.max_tokens, self.device = root, max_tokens, device
        self.model = None
        self.lock = None
        self.metrics = {"batch_size": 1, "max_tokens": max_tokens, "requested_device": device, "encode_calls": []}
        self.identity = model_identity(root)

    def __enter__(self):
        if self.device not in {"mps", "cpu"}:
            raise ValueError("Select mps or an explicit cpu run")
        configure_offline(self.root)
        lock_path = self.root / "data/.heavy-model.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = lock_path.open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.metrics["lm_studio_preflight"] = assert_lm_studio_unloaded()
            start = time.perf_counter()
            import torch
            from sentence_transformers import SentenceTransformer
            self.torch = torch
            self.metrics["import_seconds"] = time.perf_counter() - start
            if self.device == "mps":
                if not torch.backends.mps.is_available():
                    raise RuntimeError("MPS unavailable; no automatic CPU fallback")
                torch.mps.set_per_process_memory_fraction(0.6)
                self.metrics["mps_allocator_cap_bytes"] = int(torch.mps.recommended_max_memory() * 0.6)
            torch.set_num_threads(4)
            torch.manual_seed(0)
            start = time.perf_counter()
            self.model = SentenceTransformer(
                str(registered_model_path(self.root, "BAAI/bge-m3")), device=self.device,
                local_files_only=True, trust_remote_code=False,
                model_kwargs={"dtype": torch.float16 if self.device == "mps" else torch.float32,
                              "attn_implementation": "eager"},
            )
            self.model.max_seq_length = self.max_tokens
            self._sync()
            self.metrics["model_load_seconds"] = time.perf_counter() - start
            self.metrics["device"] = str(next(self.model.parameters()).device)
            self.metrics["dtype"] = str(next(self.model.parameters()).dtype)
            expected_dtype = torch.float16 if self.device == "mps" else torch.float32
            if next(self.model.parameters()).device.type != self.device or next(self.model.parameters()).dtype != expected_dtype:
                raise RuntimeError("Loaded embedding device/dtype differs from requested configuration")
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _sync(self):
        if self.device == "mps":
            self.torch.mps.synchronize()

    def encode(self, texts: list[str]):
        import numpy as np
        if self.model is None:
            raise RuntimeError("Use BGEEmbedder as a context manager")
        if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Embedding inputs must be nonempty text")
        counts = [len(self.model.tokenizer.encode(t, add_special_tokens=True, truncation=False)) for t in texts]
        if max(counts) > self.max_tokens:
            raise ValueError(f"Embedding would truncate: {max(counts)} > {self.max_tokens}; rechunk or shorten the query explicitly")
        self._sync()
        start = time.perf_counter()
        with self.torch.inference_mode():
            vectors = self.model.encode(texts, batch_size=1, show_progress_bar=False,
                                        normalize_embeddings=True, convert_to_numpy=True)
        self._sync()
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape != (len(texts), self.dimension) or not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding shape or nonfinite values")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=.02):
            raise ValueError("Embeddings are not normalized")
        self.metrics["encode_calls"].append({"inputs": len(texts), "seconds": time.perf_counter() - start,
                                            "max_token_count": max(counts), "min_token_count": min(counts)})
        self.metrics["peak_process_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if self.device == "mps":
            self.metrics["mps_driver_allocated_bytes"] = self.torch.mps.driver_allocated_memory()
            self.metrics["mps_current_allocated_bytes"] = self.torch.mps.current_allocated_memory()
        return vectors

    def __exit__(self, *args):
        self.model = None
        gc.collect()
        if hasattr(self, "torch") and self.device == "mps" and self.torch.backends.mps.is_available():
            self.torch.mps.empty_cache()
            self._sync()
            self.metrics["mps_current_after_release_bytes"] = self.torch.mps.current_allocated_memory()
        if self.lock:
            fcntl.flock(self.lock, fcntl.LOCK_UN)
            self.lock.close()
            self.lock = None
