"""Immutable source identities and atomically published dual-index snapshots.

Registering a version or building an index never changes the active corpus.
The explicit publish operation commits the generation and version selections in
one SQLite transaction, after both index builders report the exact chunk set.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from local_rag.core.observability import event, exception, observed
import time


class RegistryError(ValueError):
    """A proposed registry transition violates corpus consistency."""


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Registry:
    """Small connection-per-operation SQLite registry, safe across processes."""

    @observed("registry.initialize")
    def __init__(self, path: str | Path, source_store: str | Path | None = None):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.source_store = Path(source_store).resolve() if source_store else self.path.parent / "sources"
        self.source_store.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS document_versions (
                    version_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    document_json TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    original_source_path TEXT NOT NULL,
                    registered_at TEXT NOT NULL,
                    UNIQUE(document_id, sha256)
                );
                CREATE TABLE IF NOT EXISTS generations (
                    generation_id TEXT PRIMARY KEY,
                    versions_json TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    config_fingerprint TEXT NOT NULL,
                    artifact_dir TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL CHECK(chunk_count > 0),
                    definition_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS document_extractions (
                    version_id TEXT NOT NULL REFERENCES document_versions(version_id),
                    extraction_id TEXT NOT NULL,
                    extraction_json TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    PRIMARY KEY(version_id, extraction_id)
                );
                CREATE TABLE IF NOT EXISTS generation_chunks (
                    generation_id TEXT NOT NULL REFERENCES generations(generation_id),
                    chunk_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    version_id TEXT NOT NULL REFERENCES document_versions(version_id),
                    ordinal INTEGER NOT NULL,
                    chunk_json TEXT NOT NULL,
                    PRIMARY KEY(generation_id, chunk_id),
                    UNIQUE(generation_id, ordinal)
                );
                CREATE TABLE IF NOT EXISTS index_readiness (
                    generation_id TEXT NOT NULL REFERENCES generations(generation_id),
                    index_name TEXT NOT NULL CHECK(index_name IN ('chroma', 'bm25')),
                    chunk_set_hash TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    artifact_path TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    verified_at TEXT NOT NULL,
                    PRIMARY KEY(generation_id, index_name)
                );
                CREATE TABLE IF NOT EXISTS active_generation (
                    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
                    generation_id TEXT NOT NULL REFERENCES generations(generation_id)
                );
                CREATE TABLE IF NOT EXISTS active_versions (
                    document_id TEXT PRIMARY KEY,
                    version_id TEXT NOT NULL REFERENCES document_versions(version_id)
                );
                CREATE TABLE IF NOT EXISTS publication_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    generation_id TEXT NOT NULL REFERENCES generations(generation_id),
                    previous_generation_id TEXT,
                    decision TEXT NOT NULL,
                    published_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS version_family_idx ON document_versions(document_id);
                CREATE INDEX IF NOT EXISTS chunk_version_idx ON generation_chunks(version_id);
            """)
        event("database.schema_initialized", level="DEBUG", database="registry")

    @contextmanager
    def _connect(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        started = time.perf_counter()
        event("database.transaction.started", level="DEBUG", database="registry", write=write)
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA busy_timeout = 30000")
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
            event("database.transaction.committed", level="DEBUG", database="registry", write=write, duration_ms=(time.perf_counter()-started)*1000)
        except BaseException as exc:
            exception("database.transaction.rolled_back", exc, database="registry", write=write, duration_ms=(time.perf_counter()-started)*1000)
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _version_metadata(document: Mapping[str, Any]) -> dict[str, Any]:
        # Extraction output can change with parser configuration without changing
        # the identity or declared revision of the same immutable source bytes.
        required = ("document_id", "version_id", "sha256", "filename", "title", "language", "revision", "authority", "scope")
        missing = [key for key in required if key not in document]
        if missing:
            raise RegistryError(f"Missing document metadata: {missing}")
        if not document["document_id"] or not document["revision"] or str(document["revision"]).lower() in {"unknown", "unresolved"}:
            raise RegistryError("Document family and reviewed declared revision are required")
        if not document["authority"] or not isinstance(document["scope"], list) or not document["scope"]:
            raise RegistryError("Reviewed authority and nonempty equipment/site scope are required")
        fields = (*required, "effective_date", "supersedes_version_id", "metadata")
        result = {key: document.get(key) for key in fields}
        if "document_format" in document:
            if document["document_format"] not in {"pdf", "docx"}:
                raise RegistryError("Only PDF and DOCX source formats are supported")
            result["document_format"] = document["document_format"]
        return result

    @observed("registry.register_document")
    def register_document(self, document: Mapping[str, Any], source_path: str | Path) -> bool:
        """Verify and stage a version, preserving a hash-addressed source copy.

        Returns False for identical registration. Changed immutable metadata or
        a source/hash mismatch raises RegistryError; no version becomes active.
        """
        metadata = self._version_metadata(document)
        source = Path(source_path).resolve(strict=True)
        actual_sha = _sha(source)
        if actual_sha != metadata["sha256"]:
            raise RegistryError("Source SHA-256 does not match document metadata")
        if metadata["version_id"] != f"{metadata['document_id']}:{actual_sha}":
            raise RegistryError("version_id must contain the logical document family and full source SHA-256")
        suffix = ".docx" if metadata.get("document_format") == "docx" else ".pdf"
        snapshot = self.source_store / f"{actual_sha}{suffix}"
        if not snapshot.exists():
            # Exclusive creation preserves any earlier snapshot; no cleanup or
            # overwrite of user files occurs. Concurrent identical registrations
            # are verified below before entering the SQLite transaction.
            try:
                with snapshot.open("xb") as output, source.open("rb") as original:
                    for block in iter(lambda: original.read(1024 * 1024), b""):
                        output.write(block)
            except FileExistsError:
                pass
        if _sha(snapshot) != actual_sha:
            raise RegistryError("Historical source snapshot is incomplete or has changed")
        serialized = _json(metadata)
        extraction = {key: document[key] for key in ("parser_config_id", "parser_config", "extraction_config", "warnings", "pages", "blocks", "ingestion_status",
                                                    "document_format", "location_basis", "page_count", "ingestion_profile") if key in document}
        extraction.setdefault("warnings", [])
        extraction.setdefault("ingestion_status", "extracted" if document.get("pages") else "registered")
        extraction_json = _json(extraction)
        extraction_id = hashlib.sha256(extraction_json.encode()).hexdigest()
        with self._connect(write=True) as db:
            prior = db.execute("SELECT * FROM document_versions WHERE version_id = ?", (metadata["version_id"],)).fetchone()
            if prior:
                if prior["document_json"] != serialized or prior["source_path"] != str(snapshot):
                    raise RegistryError("Immutable document version metadata changed; explicit review is required")
                db.execute("INSERT OR IGNORE INTO document_extractions VALUES (?, ?, ?, ?)",
                           (metadata["version_id"], extraction_id, extraction_json, _now()))
                return False
            supersedes = metadata.get("supersedes_version_id")
            if supersedes:
                previous = db.execute("SELECT document_id FROM document_versions WHERE version_id = ?", (supersedes,)).fetchone()
                if previous is None or previous["document_id"] != metadata["document_id"]:
                    raise RegistryError("Superseded version must be a registered version of the same document family")
            db.execute(
                "INSERT INTO document_versions VALUES (?, ?, ?, ?, ?, ?, ?)",
                (metadata["version_id"], metadata["document_id"], actual_sha, serialized, str(snapshot), str(source), _now()),
            )
            db.execute("INSERT INTO document_extractions VALUES (?, ?, ?, ?)",
                       (metadata["version_id"], extraction_id, extraction_json, _now()))
        return True

    @staticmethod
    def _document(row: sqlite3.Row) -> dict[str, Any]:
        result = json.loads(row["document_json"])
        result.update(source_path=row["source_path"], original_source_path=row["original_source_path"], registered_at=row["registered_at"])
        return result

    @observed("registry.get_document")
    def get_document(self, version_id: str) -> dict[str, Any]:
        with self._connect() as db:
            row = db.execute("SELECT * FROM document_versions WHERE version_id = ?", (version_id,)).fetchone()
        if row is None:
            raise RegistryError(f"Unknown document version: {version_id}")
        return self._document(row)

    @observed("registry.list_versions")
    def list_versions(self, document_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as db:
            if document_id is None:
                rows = db.execute("SELECT * FROM document_versions ORDER BY document_id, registered_at, version_id").fetchall()
            else:
                rows = db.execute("SELECT * FROM document_versions WHERE document_id = ? ORDER BY registered_at, version_id", (document_id,)).fetchall()
            active = {row["version_id"] for row in db.execute("SELECT version_id FROM active_versions")}
            published = {row[0] for row in db.execute("SELECT DISTINCT gc.version_id FROM generation_chunks gc JOIN publication_events pe ON gc.generation_id = pe.generation_id")}
        return [dict(self._document(row), status="active" if row["version_id"] in active else "historical" if row["version_id"] in published else "staged") for row in rows]

    @observed("registry.get_extractions")
    def get_extractions(self, version_id: str) -> list[dict[str, Any]]:
        """Return parser-specific provenance/warnings without altering source identity."""
        self.get_document(version_id)
        with self._connect() as db:
            return [dict(json.loads(row["extraction_json"]), extraction_id=row["extraction_id"], recorded_at=row["recorded_at"])
                    for row in db.execute("SELECT * FROM document_extractions WHERE version_id = ? ORDER BY recorded_at, extraction_id", (version_id,))]

    @observed("registry.create_generation")
    def create_generation(self, generation_id: str, versions: Mapping[str, str], config: Mapping[str, Any], chunks: Sequence[Mapping[str, Any]], artifact_dir: str | Path) -> bool:
        """Store an immutable candidate corpus without publishing either index."""
        if not generation_id or not versions or not chunks:
            raise RegistryError("A generation needs an ID, explicit version selection, and nonempty chunks")
        versions = dict(versions)
        if len(set(versions.values())) != len(versions):
            raise RegistryError("A version cannot be selected for multiple document families")
        chunk_ids = [chunk.get("chunk_id") for chunk in chunks]
        if any(not isinstance(value, str) or not value for value in chunk_ids) or len(set(chunk_ids)) != len(chunk_ids):
            raise RegistryError("Chunk IDs must be nonempty and unique within a generation")
        for chunk in chunks:
            if versions.get(chunk.get("document_id")) != chunk.get("version_id"):
                raise RegistryError("Chunk references a version outside the explicitly selected snapshot")
            pages = chunk.get("pages")
            if chunk.get("document_format") == "docx":
                locations = chunk.get("locations")
                if pages != [] or not isinstance(locations, list) or not locations:
                    raise RegistryError("DOCX chunks require source locations and cannot invent physical pages")
                for location in locations:
                    if not isinstance(location, dict) or location.get("kind") not in {"paragraph", "table"}:
                        raise RegistryError("DOCX source location is invalid")
                    ordinal = location.get(location["kind"])
                    if type(ordinal) is not int or ordinal < 1 or not isinstance(location.get("section"), str):
                        raise RegistryError("DOCX source locations require positive ordinals and section references")
                    if "row" in location and (type(location["row"]) is not int or location["row"] < 1):
                        raise RegistryError("DOCX table rows require positive ordinals")
            elif not isinstance(pages, list) or not pages or any(type(page) is not int or page < 1 for page in pages):
                raise RegistryError("Every PDF chunk must preserve positive physical PDF page numbers")
            if not chunk.get("text") or not chunk.get("embedding_text"):
                raise RegistryError("Empty source or embedding text cannot enter a generation")
        if {chunk["document_id"] for chunk in chunks} != set(versions):
            raise RegistryError("Every selected document version must have at least one chunk")
        artifact_dir = Path(artifact_dir).resolve()
        version_json, config_json = _json(versions), _json(dict(config))
        definition = _json({"versions": versions, "config": dict(config), "chunks": list(chunks), "artifact_dir": str(artifact_dir)})
        definition_hash = hashlib.sha256(definition.encode()).hexdigest()
        config_fingerprint = hashlib.sha256(config_json.encode()).hexdigest()
        with self._connect(write=True) as db:
            prior = db.execute("SELECT definition_hash FROM generations WHERE generation_id = ?", (generation_id,)).fetchone()
            if prior:
                if prior["definition_hash"] != definition_hash:
                    raise RegistryError("Generation IDs are immutable; changed extraction/configuration requires a new generation")
                return False
            for family, version in versions.items():
                row = db.execute("SELECT document_id, document_json FROM document_versions WHERE version_id = ?", (version,)).fetchone()
                if row is None or row["document_id"] != family:
                    raise RegistryError("Generation selects an unknown version or the wrong logical document family")
                source_format = json.loads(row["document_json"]).get("document_format", "pdf")
                if any(chunk.get("document_format", "pdf") != source_format for chunk in chunks if chunk["document_id"] == family):
                    raise RegistryError("Chunk source format differs from the registered immutable document")
            db.execute("INSERT INTO generations VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       (generation_id, version_json, config_json, config_fingerprint, str(artifact_dir), len(chunks), definition_hash, _now()))
            db.executemany("INSERT INTO generation_chunks VALUES (?, ?, ?, ?, ?, ?)",
                           [(generation_id, chunk["chunk_id"], chunk["document_id"], chunk["version_id"], order, _json(dict(chunk))) for order, chunk in enumerate(chunks)])
        return True

    @staticmethod
    def _generation(db: sqlite3.Connection, generation_id: str) -> dict[str, Any]:
        row = db.execute("SELECT * FROM generations WHERE generation_id = ?", (generation_id,)).fetchone()
        if row is None:
            raise RegistryError(f"Unknown index generation: {generation_id}")
        result = dict(row)
        result["versions"] = json.loads(result.pop("versions_json"))
        result["config"] = json.loads(result.pop("config_json"))
        result["indexes"] = {}
        for index in db.execute("SELECT * FROM index_readiness WHERE generation_id = ? ORDER BY index_name", (generation_id,)):
            entry = dict(index)
            entry["details"] = json.loads(entry.pop("details_json"))
            result["indexes"][entry["index_name"]] = entry
        active = db.execute("SELECT generation_id FROM active_generation WHERE singleton = 1").fetchone()
        result["active"] = bool(active and active["generation_id"] == generation_id)
        result["ready"] = set(result["indexes"]) == {"chroma", "bm25"}
        result["status"] = "active" if result["active"] else "ready" if result["ready"] else "building"
        return result

    @observed("registry.get_generation")
    def get_generation(self, generation_id: str) -> dict[str, Any]:
        with self._connect() as db:
            return self._generation(db, generation_id)

    @observed("registry.list_generations")
    def list_generations(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            ids = [row[0] for row in db.execute("SELECT generation_id FROM generations ORDER BY created_at, generation_id")]
            return [self._generation(db, generation_id) for generation_id in ids]

    @observed("registry.get_chunks")
    def get_chunks(self, generation_id: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            self._generation(db, generation_id)
            return [json.loads(row[0]) for row in db.execute("SELECT chunk_json FROM generation_chunks WHERE generation_id = ? ORDER BY ordinal", (generation_id,))]

    @observed("registry.get_chunk")
    def get_chunk(self, generation_id: str, chunk_id: str) -> dict[str, Any]:
        with self._connect() as db:
            row = db.execute("SELECT chunk_json FROM generation_chunks WHERE generation_id = ? AND chunk_id = ?", (generation_id, chunk_id)).fetchone()
        if row is None:
            raise RegistryError("Chunk does not belong to the requested generation")
        return json.loads(row[0])

    @observed("registry.mark_index_ready")
    def mark_index_ready(self, generation_id: str, index_name: str, *, chunk_ids: Sequence[str], artifact_path: str | Path, details: Mapping[str, Any] | None = None) -> None:
        """Record the index builder's verified chunk set, never a bare ready flag."""
        if index_name not in {"chroma", "bm25"}:
            raise RegistryError("Only Chroma and BM25 are required generation indexes")
        artifact = Path(artifact_path).resolve(strict=True)
        with self._connect(write=True) as db:
            generation = self._generation(db, generation_id)
            if not artifact.is_relative_to(Path(generation["artifact_dir"])):
                raise RegistryError("Index artifact must live inside its immutable generation directory")
            expected = [row[0] for row in db.execute("SELECT chunk_id FROM generation_chunks WHERE generation_id = ? ORDER BY chunk_id", (generation_id,))]
            if len(set(chunk_ids)) != len(chunk_ids) or sorted(chunk_ids) != expected:
                raise RegistryError("Index chunk set does not exactly match the generation")
            chunk_set_hash = hashlib.sha256(_json(expected).encode()).hexdigest()
            content = [json.loads(row[0]) for row in db.execute("SELECT chunk_json FROM generation_chunks WHERE generation_id = ? ORDER BY chunk_id", (generation_id,))]
            content_hash = hashlib.sha256(_json([{key: chunk[key] for key in ("chunk_id", "text", "embedding_text")} for chunk in content]).encode()).hexdigest()
            verified_details = dict(details or {})
            bindings = {"corpus_content_sha256": content_hash, "generation_definition_hash": generation["definition_hash"]}
            for key, value in bindings.items():
                if key in verified_details and verified_details[key] != value:
                    raise RegistryError("Index content/generation fingerprint differs from registry snapshot")
                verified_details[key] = value
            for counterpart_name, counterpart in generation["indexes"].items():
                if counterpart_name != index_name and counterpart["details"].get("build_attempt") != verified_details.get("build_attempt"):
                    raise RegistryError("Chroma and BM25 readiness must refer to the same build attempt")
            existing = db.execute("SELECT * FROM index_readiness WHERE generation_id = ? AND index_name = ?", (generation_id, index_name)).fetchone()
            if existing:
                if existing["chunk_set_hash"] != chunk_set_hash or existing["artifact_path"] != str(artifact) or json.loads(existing["details_json"]).get("build_attempt") != verified_details.get("build_attempt"):
                    raise RegistryError("Verified index identity cannot be changed within a generation")
                return
            db.execute("INSERT INTO index_readiness VALUES (?, ?, ?, ?, ?, ?, ?)",
                       (generation_id, index_name, chunk_set_hash, len(expected), str(artifact), _json(verified_details), _now()))

    @observed("registry.reset_index_readiness")
    def reset_index_readiness(self, generation_id: str, *, decision: str) -> None:
        """Retry an unpublished build; retain source, chunk, and artifact files."""
        if not isinstance(decision, str) or not decision.strip():
            raise RegistryError("Resetting build readiness requires an explicit reason")
        with self._connect(write=True) as db:
            self._generation(db, generation_id)
            if db.execute("SELECT 1 FROM publication_events WHERE generation_id = ? LIMIT 1", (generation_id,)).fetchone():
                raise RegistryError("Published generations retain immutable verified index identities")
            db.execute("DELETE FROM index_readiness WHERE generation_id = ?", (generation_id,))

    @observed("registry.publish_generation")
    def publish_generation(self, generation_id: str, *, decision: str, expected_active_generation: str | None = None, expect_no_active_generation: bool = False) -> dict[str, Any]:
        """Atomically activate a fully verified corpus by explicit review decision."""
        event("registry.publication_requested", generation_id=generation_id, expected_active_generation=expected_active_generation, decision_present=isinstance(decision, str) and bool(decision.strip()))
        if not isinstance(decision, str) or not decision.strip():
            raise RegistryError("Publishing requires an explicit version/authority selection decision")
        with self._connect(write=True) as db:
            generation = self._generation(db, generation_id)
            if not generation["ready"]:
                raise RegistryError("Both Chroma and BM25 must be verified before publication")
            for index in generation["indexes"].values():
                if not Path(index["artifact_path"]).exists():
                    raise RegistryError("A verified index artifact is missing; previous corpus remains active")
            for family, version in generation["versions"].items():
                row = db.execute("SELECT source_path, sha256 FROM document_versions WHERE document_id = ? AND version_id = ?", (family, version)).fetchone()
                if row is None or not Path(row["source_path"]).is_file() or _sha(Path(row["source_path"])) != row["sha256"]:
                    raise RegistryError("Historical source snapshot is missing or changed")
            old = db.execute("SELECT generation_id FROM active_generation WHERE singleton = 1").fetchone()
            if expect_no_active_generation and old is not None:
                raise RegistryError("An active generation was published while the initial document was processing")
            if expected_active_generation is not None and (old is None or old[0] != expected_active_generation):
                raise RegistryError("Active generation changed during processing; previous corpus remains active")
            if old and old[0] == generation_id:
                return generation
            db.execute("DELETE FROM active_versions")
            db.executemany("INSERT INTO active_versions VALUES (?, ?)", list(generation["versions"].items()))
            db.execute("INSERT INTO active_generation VALUES (1, ?) ON CONFLICT(singleton) DO UPDATE SET generation_id = excluded.generation_id", (generation_id,))
            db.execute("INSERT INTO publication_events (generation_id, previous_generation_id, decision, published_at) VALUES (?, ?, ?, ?)",
                       (generation_id, old[0] if old else None, decision.strip(), _now()))
            return self._generation(db, generation_id)

    @observed("registry.get_active_generation")
    def get_active_generation(self) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT generation_id FROM active_generation WHERE singleton = 1").fetchone()
            return self._generation(db, row[0]) if row else None

    @observed("registry.get_active_versions")
    def get_active_versions(self) -> dict[str, str]:
        with self._connect() as db:
            return {row[0]: row[1] for row in db.execute("SELECT document_id, version_id FROM active_versions ORDER BY document_id")}

    @observed("registry.publication_events")
    def publication_events(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM publication_events ORDER BY event_id")]
