"""Local BGE reranking with an explicit pair-token budget and memory lifecycle."""
from __future__ import annotations

from copy import deepcopy
import fcntl
import gc
from pathlib import Path
import resource
import sys
import time

from local_rag.core.artifacts import configure_offline
from local_rag.models.assets import model_path as registered_model_path, verified_identity
from local_rag.models.embedding import assert_lm_studio_unloaded
from local_rag.core.observability import event, observed
from local_rag.retrieval.observability import sources


def reranker_identity(root: Path, *, verify_weights=True) -> dict:
    return verified_identity(root, "BAAI/bge-reranker-v2-m3", verify_weights=verify_weights)


class BGEReranker:
    def __init__(self, root: Path, *, max_tokens=384, device="mps"):
        if not isinstance(max_tokens, int) or not 32 <= max_tokens <= 384:
            raise ValueError("Reranking token budget must remain within the verified 32–384 range")
        self.root, self.max_tokens, self.device = Path(root), max_tokens, device
        self.model = None
        self.lock = None
        self.metrics = {"batch_size": 1, "max_tokens": max_tokens, "requested_device": device, "rerank_calls": []}
        start = time.perf_counter()
        self.identity = reranker_identity(self.root)
        self.metrics["asset_verification_seconds"] = time.perf_counter() - start

    @observed("model.reranker_load")
    def __enter__(self):
        if self.device not in {"mps", "cpu"}:
            raise ValueError("Select mps or explicit cpu; automatic fallback is disabled")
        configure_offline(self.root)
        lock_path = self.root / "data/.heavy-model.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = lock_path.open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.metrics["lm_studio_preflight"] = assert_lm_studio_unloaded()
            started = time.perf_counter()
            import torch
            from sentence_transformers import CrossEncoder
            self.torch = torch
            self.metrics["import_seconds"] = time.perf_counter() - started
            if self.device == "mps":
                if not torch.backends.mps.is_available():
                    raise RuntimeError("MPS unavailable; automatic CPU fallback is disabled")
                torch.mps.set_per_process_memory_fraction(0.6)
                self.metrics["mps_allocator_cap_bytes"] = int(torch.mps.recommended_max_memory() * 0.6)
            torch.set_num_threads(4)
            torch.manual_seed(0)
            dtype = torch.float16 if self.device == "mps" else torch.float32
            started = time.perf_counter()
            self.model = CrossEncoder(str(registered_model_path(self.root, "BAAI/bge-reranker-v2-m3")),
                                      device=self.device, max_length=self.max_tokens,
                                      local_files_only=True, trust_remote_code=False,
                                      model_kwargs={"dtype": dtype, "attn_implementation": "eager"})
            self._sync()
            self.metrics["model_load_seconds"] = time.perf_counter() - started
            first = next(self.model.model.parameters())
            self.metrics["device"], self.metrics["dtype"] = str(first.device), str(first.dtype)
            if first.device.type != self.device or first.dtype != dtype:
                raise RuntimeError("Loaded reranker device/dtype does not match requested configuration")
            self.metrics["score_interpretation"] = "Sigmoid relevance score, not calibrated truth or safety probability"
            self.metrics["activation"] = type(self.model.activation_fn).__name__
            del first
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _sync(self):
        if self.device == "mps":
            self.torch.mps.synchronize()

    @observed("model.reranker_inference")
    def rerank(self, question: str, candidates: list[dict], top_k=8) -> list[dict]:
        import numpy as np
        if self.model is None:
            raise RuntimeError("Use BGEReranker as a context manager")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Reranking requires a nonempty question")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be positive")
        if not candidates:
            return []
        if len({c["chunk_id"] for c in candidates}) != len(candidates):
            raise ValueError("Reranking input must contain unique chunk IDs")
        passages = [candidate.get("embedding_text") or candidate.get("text") for candidate in candidates]
        if any(not isinstance(text, str) or not text.strip() for text in passages):
            raise ValueError("Reranking passages must contain source text")
        counts = [len(self.model.tokenizer.encode(question, text_pair=passage,
                                                   add_special_tokens=True, truncation=False))
                  for passage in passages]
        too_long = [{"chunk_id": candidate["chunk_id"], "tokens": count}
                    for candidate, count in zip(candidates, counts) if count > self.max_tokens]
        if too_long:
            raise ValueError(f"Reranking would truncate query/passage pairs above {self.max_tokens}: {too_long}")
        self._sync()
        started = time.perf_counter()
        with self.torch.inference_mode():
            scores = self.model.predict([(question, passage) for passage in passages], batch_size=1,
                                        show_progress_bar=False, convert_to_numpy=True)
        self._sync()
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        if len(scores) != len(candidates) or not np.isfinite(scores).all():
            raise ValueError("Reranker returned an invalid score vector")
        self.metrics["rerank_calls"].append({"pairs": len(candidates), "seconds": time.perf_counter()-started,
                                            "max_pair_tokens": max(counts), "min_pair_tokens": min(counts)})
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        self.metrics["peak_process_rss_bytes"] = int(rss if sys.platform == "darwin" else rss * 1024)
        if self.device == "mps":
            self.metrics["mps_driver_allocated_bytes"] = self.torch.mps.driver_allocated_memory()
            self.metrics["mps_current_allocated_bytes"] = self.torch.mps.current_allocated_memory()
        ranked = sorted(zip(candidates, scores), key=lambda pair: (-float(pair[1]), pair[0]["chunk_id"]))[:top_k]
        result = [{**deepcopy(candidate), "rank": rank, "score": float(score),
                 "reranker_score": float(score), "rrf_rank": candidate.get("rrf_rank", candidate.get("rank")),
                 "rrf_score": candidate.get("rrf_score", candidate.get("score"))}
                for rank, (candidate, score) in enumerate(ranked, 1)]
        event("retrieval.reranked_results", level="DEBUG", model="bge-reranker-v2-m3", results=sources(result),
              pairs=len(candidates), duration_ms=(time.perf_counter()-started)*1000,
              max_pair_tokens=max(counts), peak_process_rss_bytes=self.metrics["peak_process_rss_bytes"])
        return result

    @observed("model.reranker_release")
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
