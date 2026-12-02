"""Expanded RRF with an integrity-checked local query-vector cache.

Only query embeddings are cached. Rankings, source evidence and answers are
recomputed by the unchanged retrieval pipeline. A cache hit never opens a BGE
model; a miss uses the existing model's exclusive heavy-model lifecycle.
"""
from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager
import fcntl
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import tempfile
import time

from local_rag.core.artifacts import canonical, digest, file_sha256
from local_rag.core.observability import event, exception, observed
from local_rag.models import embedding as embedding_model
from local_rag.retrieval.hybrid import collect_candidates, collect_lexical_candidates


CACHE_SCHEMA = "local-rag-query-embedding-v1"


class CacheIntegrityError(ValueError):
    """An existing cache record cannot be trusted; preserve it for inspection."""


class QueryCacheMiss(RuntimeError):
    """A cache-only request needs an embedding that has not been recorded."""


class QueryEmbeddingUnavailable(RuntimeError):
    """A recognized resource preflight prevented any model construction."""


def _available_embedder(root, settings):
    # Check before constructing or loading BGE. Its original locked preflight
    # remains in place as well, including protection against state changes.
    try:
        embedding_model.assert_lm_studio_unloaded()
    except RuntimeError as exc:
        reason = str(exc)
        if (reason.startswith("Unload LM Studio models before BGE inference:")
                or reason == "Cannot verify LM Studio model state. Make its local API reachable with all models unloaded before BGE inference."):
            raise QueryEmbeddingUnavailable(reason) from exc
        raise
    return embedding_model.BGEEmbedder(root, max_tokens=settings["max_tokens"], device=settings["device"])


def _validate_settings(settings):
    if type(settings.get("dimension")) is not int or not 1 <= settings["dimension"] <= 4096:
        raise ValueError("Invalid query-vector dimension")
    if type(settings.get("max_tokens")) is not int or not 1 <= settings["max_tokens"] <= 256:
        raise ValueError("Query token budget must remain within the verified 256-token limit")
    if settings.get("normalize_embeddings") is not True or settings.get("output_dtype") != "float32":
        raise ValueError("Cached queries must use normalized float32 output vectors")
    if settings.get("tokenizer") != {"add_special_tokens": True, "truncation": False}:
        raise ValueError("Cached queries require explicit special tokens and no truncation")


class QueryEmbeddingCache:
    """JSON float32 vectors with immutable keys and atomic, serialized writes.

    SHA-256 detects accidental corruption and mismatched cache records; it is
    not authentication against a writer who controls this local directory.
    """
    def __init__(self, directory: Path, *, generation_id: str, model_identity: dict, settings: dict):
        if not isinstance(generation_id, str) or not generation_id:
            raise ValueError("Query cache requires a pinned generation")
        if not isinstance(model_identity, dict) or not model_identity:
            raise ValueError("Query cache requires the approved embedding identity")
        _validate_settings(settings)
        self.directory = Path(directory).resolve()
        self.identity = deepcopy(model_identity)
        self.settings = deepcopy(settings)
        self.generation_id = generation_id
        # Fail before creating directories if identity/settings are not canonical JSON.
        canonical({"identity": self.identity, "settings": self.settings})
        self.directory.mkdir(parents=True, exist_ok=True)

    def descriptor(self, query):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Cached query text must be nonempty")
        return {"schema": CACHE_SCHEMA, "generation_id": self.generation_id,
                "model_identity": deepcopy(self.identity), "settings": deepcopy(self.settings), "query": query}

    def key(self, query):
        return digest(self.descriptor(query))

    def path(self, query):
        return self.directory / f"{self.key(query)}.json"

    @contextmanager
    def _lock(self, *, exclusive=False):
        with (self.directory / ".query-cache.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _validate(self, record, query):
        try:
            payload = record["payload"]
            if record["payload_sha256"] != digest(payload):
                raise ValueError("payload checksum differs")
            if payload["descriptor"] != self.descriptor(query) or record["key"] != self.key(query):
                raise ValueError("query/model/generation/settings identity differs")
            count = payload["token_count"]
            if type(count) is not int or not 1 <= count <= self.settings["max_tokens"]:
                raise ValueError("token count exceeds the explicit budget")
            vector = payload["vector"]
            if not isinstance(vector, list) or len(vector) != self.settings["dimension"]:
                raise ValueError("vector dimension differs")
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in vector):
                raise ValueError("vector has nonfinite or nonnumeric values")
            if not math.isclose(math.sqrt(sum(value*value for value in vector)), 1.0, abs_tol=.02):
                raise ValueError("vector is not normalized")
            return deepcopy(payload)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise CacheIntegrityError(f"Invalid query embedding cache record {self.path(query).name}: {exc}") from exc

    def _read(self, query):
        path = self.path(query)
        if not path.exists():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            raise CacheIntegrityError(f"Cannot read query embedding cache record {path.name}: {exc}") from exc
        return self._validate(record, query)

    def get(self, query):
        with self._lock():
            return self._read(query)

    def put(self, query, vector, *, token_count):
        # Preserve the exact float32 values produced by the existing embedder.
        import numpy as np
        vector = np.asarray(vector, dtype=np.float32)
        payload = {"descriptor": self.descriptor(query), "token_count": token_count, "vector": vector.tolist()}
        record = {"key": self.key(query), "payload": payload, "payload_sha256": digest(payload)}
        self._validate(record, query)
        with self._lock(exclusive=True):
            existing = self._read(query)
            if existing is not None:
                if existing != payload:
                    raise CacheIntegrityError("An existing immutable query record differs; refusing to overwrite it")
                return existing
            path = self.path(query)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.directory,
                                                 prefix=f".{record['key']}.", suffix=".tmp", delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(canonical(record) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                # Publish a complete file without overwriting a concurrent creator.
                os.link(temporary, path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        return deepcopy(payload)


class CachedQueryEmbedder:
    """Lazy adapter for RetrievalSnapshot's existing identity/encode interface."""
    def __init__(self, *, identity: dict, settings: dict, embedder_factory, cache=None, cache_only=False):
        _validate_settings(settings)
        if cache_only and cache is None:
            raise ValueError("cache_only requires an enabled query cache")
        if cache is not None and (cache.identity != identity or cache.settings != settings):
            raise ValueError("Cache and query embedder identity/settings differ")
        self.identity, self.settings = deepcopy(identity), deepcopy(settings)
        self.cache, self.factory, self.cache_only = cache, embedder_factory, cache_only
        self.model = self.manager = None
        self.active = False
        self.used = False
        self.metrics = {"cache_enabled": cache is not None, "cache_only": cache_only,
                        "cache_directory": str(cache.directory) if cache else None,
                        "hits": 0, "misses": 0, "lookup_seconds": 0.0, "write_seconds": 0.0,
                        "model_loaded": False, "model_load_seconds": None, "model_release_seconds": None,
                        "model_metrics": None, "queries": [],
                        "load_timing_scope": "Factory construction and managed model context entry; inner model_metrics separately record weight loading and imports"}

    def __enter__(self):
        if self.used:
            raise RuntimeError("A cached query embedder is scoped to one retrieval request")
        self.active = self.used = True
        return self

    @observed("model.bge_ensure_loaded")
    def _load(self):
        if self.model is not None:
            return
        started = time.perf_counter()
        self.manager = self.factory()
        if self.manager.identity != self.identity:
            raise ValueError("Lazy embedding model differs from the pinned query/index identity")
        if self.manager.max_tokens != self.settings["max_tokens"] or self.manager.device != self.settings["device"]:
            raise ValueError("Lazy embedding settings differ from the cache contract")
        self.model = self.manager.__enter__()
        self.metrics["model_loaded"] = True
        self.metrics["model_load_seconds"] = time.perf_counter() - started
        event("model.loaded", model="bge-m3", duration_ms=self.metrics["model_load_seconds"]*1000,
              device=self.settings["device"], max_tokens=self.settings["max_tokens"])
        if self.model.identity != self.identity:
            raise ValueError("Loaded embedding model changed identity")

    @observed("embedding.queries")
    def encode(self, texts):
        if not self.active:
            raise RuntimeError("Use CachedQueryEmbedder as a context manager")
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding queries must be nonempty text")
        import numpy as np
        vectors = []
        for query in texts:
            started = time.perf_counter()
            cached = self.cache.get(query) if self.cache else None
            elapsed = time.perf_counter() - started
            self.metrics["lookup_seconds"] += elapsed
            observation = {"query_sha256": digest(query), "cache_key": self.cache.key(query) if self.cache else None,
                           "hit": cached is not None, "lookup_seconds": elapsed}
            self.metrics["queries"].append(observation)
            event("embedding.cache_hit" if cached is not None else "embedding.cache_miss", level="DEBUG",
                  query_sha256=observation["query_sha256"], cache_key=observation["cache_key"],
                  cache_enabled=self.cache is not None, cache_only=self.cache_only,
                  duration_ms=elapsed*1000)
            if cached is not None:
                self.metrics["hits"] += 1
                observation["token_count"] = cached["token_count"]
                vectors.append(cached["vector"])
                continue
            self.metrics["misses"] += 1
            if self.cache_only:
                raise QueryCacheMiss("Exact query embedding is not cached for this model, generation and settings")
            self._load()
            count = len(self.model.model.tokenizer.encode(query, add_special_tokens=True, truncation=False))
            if not 1 <= count <= self.settings["max_tokens"]:
                raise ValueError(f"Query embedding would truncate: {count} > {self.settings['max_tokens']}")
            inference_started = time.perf_counter()
            encoded = np.asarray(self.model.encode([query]), dtype=np.float32)
            event("embedding.inferred", model="bge-m3", token_count=count,
                  query_sha256=observation["query_sha256"], duration_ms=(time.perf_counter()-inference_started)*1000)
            if encoded.shape != (1, self.settings["dimension"]) or not np.isfinite(encoded).all():
                raise ValueError("Query embedding returned invalid dimensions or values")
            if not np.allclose(np.linalg.norm(encoded, axis=1), 1, atol=.02):
                raise ValueError("Query embedding is not normalized")
            observation["token_count"] = count
            if self.cache:
                started = time.perf_counter()
                self.cache.put(query, encoded[0], token_count=count)
                self.metrics["write_seconds"] += time.perf_counter() - started
            vectors.append(encoded[0])
        return np.asarray(vectors, dtype=np.float32)

    def __exit__(self, exc_type, exc, traceback):
        try:
            if self.model is not None:
                started = time.perf_counter()
                released = False
                try:
                    self.manager.__exit__(exc_type, exc, traceback)
                    released = True
                finally:
                    self.metrics["model_release_seconds"] = time.perf_counter() - started
                    self.metrics["model_metrics"] = deepcopy(self.model.metrics)
                    event("model.released" if released else "model.release_failed", level="INFO" if released else "ERROR", model="bge-m3", duration_ms=self.metrics["model_release_seconds"]*1000,
                          peak_process_rss_bytes=self.model.metrics.get("peak_process_rss_bytes"),
                          mps_current_after_release_bytes=self.model.metrics.get("mps_current_after_release_bytes"))
        finally:
            self.active = False
            self.model = self.manager = None


def _settings(snapshot):
    config = snapshot.generation["config"]
    if config["embedding_device"] != "mps" or config["embedding_dtype"] != "float16":
        raise ValueError("Optimized retrieval requires the verified MPS float16 index configuration")
    return {"implementation": CACHE_SCHEMA, "embedding_source_sha256": file_sha256(Path(embedding_model.__file__)),
            "dimension": config["embedding_dimension"], "max_tokens": config["max_tokens"],
            "device": config["embedding_device"], "model_dtype": config["embedding_dtype"], "output_dtype": "float32",
            "normalize_embeddings": True, "batch_size": 1,
            "tokenizer": {"add_special_tokens": True, "truncation": False},
            "runtime": {"python": platform.python_version(), **{name: metadata.version(name) for name in
                       ("torch", "transformers", "sentence-transformers", "tokenizers", "numpy")}}}


@observed("retrieval.optimized")
def collect_candidates_optimized(root, snapshot, question, config, *, cache_dir=None, use_cache=True,
                                 cache_only=False, document_ids=None, scope=None, embedder_factory=None):
    """Preserve expanded-RRF semantics while avoiding BGE loading on exact hits.

    Current local model assets, including weight checksums, are verified before
    consulting the cache. This reads files but does not instantiate model
    weights, import torch/transformers, or contact LM Studio on an all-hit run.
    """
    started = time.perf_counter()
    root = Path(root)
    verification_start = time.perf_counter()
    identity = embedding_model.model_identity(root, verify_weights=True)
    if identity != snapshot.generation["config"]["embedding_model"]:
        raise ValueError("Current embedding model differs from the frozen index model")
    verification_seconds = time.perf_counter() - verification_start
    settings = _settings(snapshot)
    cache = QueryEmbeddingCache(cache_dir or root / "data/query_embedding_cache", generation_id=snapshot.generation_id,
                                model_identity=identity, settings=settings) if use_cache else None
    factory = embedder_factory or (lambda: _available_embedder(root, settings))
    embedder = CachedQueryEmbedder(identity=identity, settings=settings, embedder_factory=factory,
                                  cache=cache, cache_only=cache_only)
    try:
        with embedder:
            result = collect_candidates(snapshot, question, embedder, config, document_ids=document_ids, scope=scope)
        result.update(mode="hybrid_rrf", semantic_available=True)
    except QueryEmbeddingUnavailable as exc:
        event("embedding.unavailable", level="WARNING", reason_code="lm_studio_resource_preflight",
              error_type=type(exc).__name__, model_loaded=embedder.metrics["model_loaded"],
              resource_fallback=config.get("resource_fallback", False), cache_only=cache_only)
        if not config.get("resource_fallback", False) or cache_only or embedder.metrics["model_loaded"]:
            raise
        # Only a pre-inference resource condition reaches here. Cache corruption,
        # identity/index failures, token limits and uncertain cleanup still fail.
        # Discard incomplete semantic results and recompute every lexical variant.
        result = collect_lexical_candidates(snapshot, question, config, document_ids=document_ids, scope=scope)
        result.update(degradation_reason=str(exc), reason_code="embedding_model_unavailable")
    result["optimization"] = {**embedder.metrics, "asset_verification_seconds": verification_seconds,
                               "total_seconds": time.perf_counter() - started, "settings": settings,
                               "cache_scope": "Exact query vectors only; source retrieval, RRF and answer generation are never cached"}
    event("embedding.cache_summary", hits=embedder.metrics["hits"], misses=embedder.metrics["misses"],
          model_loaded=embedder.metrics["model_loaded"], mode=result.get("mode"),
          semantic_available=result.get("semantic_available"), duration_ms=(time.perf_counter()-started)*1000)
    return result
