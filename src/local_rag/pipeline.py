"""Stage immutable extraction snapshots, build both indexes, then publish explicitly."""
from __future__ import annotations

from pathlib import Path
import platform
import time
import uuid

from local_rag.core.artifacts import configure_offline, digest, file_sha256, read_json, write_json
from local_rag.core.observability import event, observed, span
from local_rag.models.embedding import BGEEmbedder, LocalTokenizer, model_identity
from local_rag.retrieval.lexical import TOKENIZER_ID, LexicalIndex, build_bm25
from local_rag.retrieval.semantic import SemanticIndex, build_chroma
from local_rag.storage.registry import Registry


class _ObservedIndexEncoder:
    """Time the existing encoder context without altering exception suppression."""

    def __init__(self, factory, *, encoder_kind):
        self.factory = factory
        self.encoder_kind = encoder_kind

    def __enter__(self):
        with span("index.embedding.load", encoder_kind=self.encoder_kind):
            self.context = self.factory()
            return type(self.context).__enter__(self.context)

    def __exit__(self, exc_type, exc_value, traceback):
        with span("index.embedding.release", encoder_kind=self.encoder_kind):
            return type(self.context).__exit__(self.context, exc_type, exc_value, traceback)


def registry_for(root: Path) -> Registry:
    return Registry(root / "data/sqlite/registry.sqlite3")


@observed("pipeline.stage_corpus")
def stage_corpus(root: Path, *, manifest_path: Path | None = None, max_tokens=256, overlap_tokens=40) -> dict:
    from local_rag.ingestion import extract_document, chunk_document
    if not 64 <= max_tokens <= 256:
        raise ValueError("Phase 2 supports token limits from 64 to the measured 256-token cap")
    if not 0 <= overlap_tokens < max_tokens // 2:
        raise ValueError("Overlap must be nonnegative and less than half the token cap")
    started = time.perf_counter()
    configure_offline(root)
    manifest = read_json(manifest_path or root / "config/corpus.json")
    registry = registry_for(root)
    tokenizer = LocalTokenizer(root / "data/models/bge-m3", root)
    identity = model_identity(root)
    config = {
        "pipeline_version": "phase2-v1", "manifest": manifest,
        "max_tokens": max_tokens, "overlap_tokens": overlap_tokens,
        "embedding_model": identity, "embedding_dimension": 1024,
        "embedding_dtype": "float16", "embedding_device": "mps",
        "normalization": True, "lexical_tokenizer": TOKENIZER_ID,
        "dependency_lock_sha256": file_sha256(root / "requirements.lock.txt"),
        "python": platform.python_version(), "architecture": platform.machine(),
    }
    documents, chunks, created_versions = [], [], 0
    for metadata in manifest["documents"]:
        source = root / "data/documents" / metadata["filename"]
        if source.resolve().parent != (root / "data/documents").resolve():
            raise ValueError("Manifest filename must identify a direct child of data/documents")
        document = extract_document(source, metadata)
        part = chunk_document(document, tokenizer, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
        if not part or any(c["token_count"] > max_tokens for c in part):
            raise ValueError("Empty corpus contribution or oversized chunk")
        created_versions += registry.register_document(document, source)
        documents.append(document)
        chunks.extend(part)
    versions = {d["document_id"]: d["version_id"] for d in documents}
    if len(versions) != len(documents):
        raise ValueError("One explicitly selected version per document family is required")
    config["parser_configs"] = [d.get("parser_config_id") for d in documents]
    config["chunker_configs"] = sorted({c["chunking_config_id"] for c in chunks})
    generation_id = "gen_" + digest({"versions": versions, "config": config, "chunks": chunks})[:24]
    extraction_dir = root / "data/extracted" / generation_id
    for document in documents:
        write_json(extraction_dir / f"{document['document_id']}.json", document, immutable=True)
    write_json(extraction_dir / "chunks.json", chunks, immutable=True)
    created = registry.create_generation(generation_id, versions, config, chunks, root / "data/indexes" / generation_id)
    write_json(root / "data/extracted/staged.json", {"generation_id": generation_id})
    event("ingestion.corpus_staged", generation_id=generation_id, created_generation=created, created_versions=created_versions, document_count=len(documents), chunk_count=len(chunks))
    return {"generation_id": generation_id, "created_generation": created,
            "created_versions": created_versions, "documents": len(documents),
            "pages": sum(len(d["pages"]) for d in documents), "chunks": len(chunks),
            "max_chunk_tokens": max(c["token_count"] for c in chunks),
            "warnings": {d["document_id"]: d["warnings"] for d in documents},
            "extraction_dir": str(extraction_dir), "seconds": time.perf_counter() - started,
            "active_generation": (registry.get_active_generation() or {}).get("generation_id")}


@observed("pipeline.validate_indexes")
def validate_indexes(registry: Registry, generation_id: str) -> dict:
    generation = registry.get_generation(generation_id)
    if not generation["ready"]:
        raise ValueError("Both indexes must be ready before validation/publication")
    chunks = registry.get_chunks(generation_id)
    ids = [c["chunk_id"] for c in chunks]
    lexical = generation["indexes"]["bm25"]
    if file_sha256(Path(lexical["artifact_path"])) != lexical["details"]["sha256"]:
        raise ValueError("Lexical artifact checksum mismatch")
    LexicalIndex(Path(lexical["artifact_path"]), generation_id, ids)
    semantic = SemanticIndex(Path(generation["indexes"]["chroma"]["artifact_path"]), generation_id, ids)
    stored = semantic.collection.get(include=["documents", "metadatas"])
    lookup = {c["chunk_id"]: c for c in chunks}
    for identifier, text, metadata in zip(stored["ids"], stored["documents"], stored["metadatas"]):
        chunk = lookup[identifier]
        if text != chunk["embedding_text"] or any(metadata[k] != chunk[k] for k in ("document_id", "version_id", "revision")):
            raise ValueError("Chroma text/provenance mismatch")
    return {"generation_id": generation_id, "verified_chunk_count": len(ids), "both_indexes_verified": True}


@observed("pipeline.index_generation")
def index_generation(root: Path, generation_id: str, *, activate=False, decision="", encoder_factory=None) -> dict:
    started = time.perf_counter()
    configure_offline(root)
    registry = registry_for(root)
    generation = registry.get_generation(generation_id)
    if activate and not decision.strip():
        raise ValueError("Publishing requires an explicit authority-selection decision")
    if generation["ready"]:
        checks = validate_indexes(registry, generation_id)
        if activate:
            registry.publish_generation(generation_id, decision=decision)
        event("index.build_completed", generation_id=generation_id, reused=True, activated=activate, chunk_count=checks["verified_chunk_count"])
        return {**checks, "reused_existing_indexes": True, "seconds": time.perf_counter() - started}
    if generation["indexes"]:
        registry.reset_index_readiness(generation_id, decision="Retry incomplete index build; preserve prior attempt artifacts")
    chunks = registry.get_chunks(generation_id)
    attempt = Path(generation["artifact_dir"]) / ("build_" + uuid.uuid4().hex[:12])
    attempt.mkdir(parents=True, exist_ok=False)
    encoder_kind = "bge-m3" if encoder_factory is None else "injected_encoder"
    if encoder_factory is None:
        # Verify approved assets before loading; never substitute or download a model.
        identity = model_identity(root, verify_weights=True)
        if identity != generation["config"]["embedding_model"]:
            raise ValueError("Model identity differs from staged generation")
        encoder_factory = lambda: BGEEmbedder(root, max_tokens=generation["config"]["max_tokens"])
    with _ObservedIndexEncoder(encoder_factory, encoder_kind=encoder_kind) as encoder:
        with span("index.embedding.inference", encoder_kind=encoder_kind, chunk_count=len(chunks)):
            vectors = encoder.encode([c["embedding_text"] for c in chunks])
        if vectors.shape != (len(chunks), generation["config"]["embedding_dimension"]):
            raise ValueError("Embedding dimension differs from generation configuration")
        dense_info = build_chroma(attempt / "chroma", generation_id, chunks, vectors)
    # The BGE context exits before building lexical artifacts or publishing.
    registry.mark_index_ready(generation_id, "chroma", chunk_ids=[c["chunk_id"] for c in chunks],
                              artifact_path=attempt / "chroma", details={**dense_info, "build_attempt": attempt.name})
    build_bm25(attempt / "bm25.json", generation_id, chunks)
    registry.mark_index_ready(generation_id, "bm25", chunk_ids=[c["chunk_id"] for c in chunks],
                              artifact_path=attempt / "bm25.json", details={"sha256": file_sha256(attempt / "bm25.json"), "build_attempt": attempt.name})
    checks = validate_indexes(registry, generation_id)
    result = {**checks, "reused_existing_indexes": False, "model_metrics": encoder.metrics,
              "artifact_dir": str(attempt), "seconds": time.perf_counter() - started}
    write_json(attempt / "build_report.json", result, immutable=True)
    if activate:
        registry.publish_generation(generation_id, decision=decision)
    event("index.build_completed", generation_id=generation_id, reused=False, activated=activate, chunk_count=len(chunks), duration_ms=(time.perf_counter()-started)*1000)
    return result
