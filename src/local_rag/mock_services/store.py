"""SQLite operational fixtures and transactionally idempotent approved draft writes.

This module has no real operational connections. Public HTTP routes must not
expose propose/record_decision/execute_approved as unguarded tools. The graph
coordinates these methods after its evidence policy and explicit decision API.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
import inspect
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from local_rag.core.observability import event, exception, log_context, fingerprint

from .schemas import (
    AssetArgs, AssetRecord, AssetResult, CatalogPart, DecisionArgs, EvidenceGate,
    PartRecord, Proposal, SearchPartsArgs, SearchPartsResult, StockArgs, StockResult,
    WorkOrderArgs, WorkOrderPayload, WorkOrderRecord, WorkOrderResult, WorkOrdersResult,
)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def iso(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


class StoreError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _observed_store(function):
    """Record transaction outcomes without copying reports or operational rows."""
    signature = inspect.signature(function)

    @wraps(function)
    def run(self, *args, **kwargs):
        arguments = signature.bind(self, *args, **kwargs).arguments
        payload = arguments.get("payload") or {}
        payload = payload if isinstance(payload, dict) else {}
        private = (arguments.get("query"), arguments.get("reason"), payload.get("title"),
                   payload.get("user_report"), payload.get("evidence_question"))
        with log_context(request_id=arguments.get("request_id"), session_id=arguments.get("session_id"),
                         sensitive_values=private):
            started = time.perf_counter()
            event("mock.operation.started", level="DEBUG", operation=function.__name__, simulation=True)
            try:
                result = function(self, *args, **kwargs)
            except Exception as exc:
                exception("mock.operation.failed", exc, operation=function.__name__, simulation=True,
                          reason_code=getattr(exc, "code", None), duration_seconds=time.perf_counter()-started)
                raise
            safe = {key: result[key] for key in ("status", "proposal_id", "work_order_id", "decision", "generation_id")
                    if isinstance(result, dict) and key in result}
            if isinstance(result, dict):
                safe["result_count"] = len(result.get("parts", result.get("work_orders", [])))
            elif isinstance(result, list):
                safe["result_count"] = len(result)
            event("mock.operation.completed", operation=function.__name__, simulation=True,
                  duration_seconds=time.perf_counter()-started, **safe)
            return result
    return run


class MockStore:
    def __init__(self, path, catalog, *, clock=time.time, fixture_version="phase4-fixtures-v1"):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock, self.fixture_version = clock, fixture_version
        self.catalog = [CatalogPart.model_validate(part).model_dump() for part in catalog]
        if len({part["part_id"] for part in self.catalog}) != len(self.catalog):
            raise ValueError("Catalog IDs must be unique")
        with self._db(write=True, operation="__init__") as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS parts (part_id TEXT PRIMARY KEY, record_json TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS assets (asset_id TEXT PRIMARY KEY, record_json TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS proposals (
                    proposal_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, request_id TEXT NOT NULL,
                    proposal_json TEXT NOT NULL, expires_epoch REAL NOT NULL,
                    UNIQUE(session_id,request_id));
                CREATE TABLE IF NOT EXISTS work_orders (
                    work_order_id TEXT PRIMARY KEY, asset_id TEXT NOT NULL,
                    proposal_id TEXT UNIQUE REFERENCES proposals(proposal_id), record_json TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS audit (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_json TEXT NOT NULL);
            """)
            # executescript commits any prior transaction; acquire the write
            # lock again before inspecting and possibly creating fixture rows.
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT value FROM metadata WHERE key='fixture_version'").fetchone()
            if prior and prior[0] != fixture_version:
                raise StoreError("fixture_changed", "An existing fixture database cannot be silently reseeded")
            catalog_hash = digest(self.catalog)
            prior_catalog = db.execute("SELECT value FROM metadata WHERE key='catalog_hash'").fetchone()
            if prior_catalog and prior_catalog[0] != catalog_hash:
                raise StoreError("catalog_changed", "Existing fixture identities differ from the verified catalog")
            if not prior:
                db.execute("INSERT INTO metadata VALUES ('fixture_version',?)", (fixture_version,))
                db.execute("INSERT INTO metadata VALUES ('catalog_hash',?)", (catalog_hash,))
                self._seed(db)

    @contextmanager
    def _db(self, *, write=False, operation="transaction"):
        started = time.perf_counter()
        db = None
        event("mock.database.started", level="DEBUG", database="operations.sqlite3",
              operation=operation, write=write, simulation=True)
        try:
            db = sqlite3.connect(self.path, timeout=30)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA busy_timeout=30000")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
            event("mock.database.committed", level="INFO" if write else "DEBUG",
                  database="operations.sqlite3", operation=operation, write=write,
                  duration_seconds=time.perf_counter()-started, simulation=True)
        except BaseException as exc:
            if db is not None:
                db.rollback()
            exception("mock.database.rolled_back", exc, database="operations.sqlite3",
                      operation=operation, write=write, simulation=True,
                      duration_seconds=time.perf_counter()-started)
            raise
        finally:
            if db is not None:
                db.close()

    def _meta(self):
        return {"simulation": True, "label": "SIMULATED", "fixture_version": self.fixture_version,
                "observed_at": iso(self.clock())}

    def _seed(self, db):
        for index, part in enumerate(self.catalog):
            known = part["mapping_status"] == "mapped"
            quantity = (0 if index == 0 else 3 + index) if known else None
            record = PartRecord.model_validate({**part, **self._meta(), "stock_quantity": quantity,
                    "stock_unit": "unit", "warehouse_location": f"SIM-A{index//4+1}-B{index%4+1}" if known else None,
                    "revision": 1}).model_dump()
            db.execute("INSERT INTO parts VALUES (?,?)", (record["part_id"], canonical(record)))
        asset = AssetRecord.model_validate({**self._meta(), "asset_id": "SIM-ASSET-001",
            "name": "Asset dimostrativo", "equipment": "DEMO-MACHINE", "site_context": "Area dimostrativa",
            "asset_mapping": "synthetic fixture association; not a documented serial number", "revision": 1}).model_dump()
        db.execute("INSERT INTO assets VALUES (?,?)", (asset["asset_id"], canonical(asset)))
        payload = WorkOrderPayload(asset_id=asset["asset_id"], title="Segnalazione dimostrativa iniziale",
                                   user_report="Record sintetico per la dimostrazione; nessun intervento reale.").model_dump()
        order = WorkOrderRecord.model_validate({**self._meta(), "work_order_id": "SIM-WO-SEED-001",
            "proposal_id": None, "status": "draft", "payload": payload,
            "description_source": "user_report_not_verified_maintenance_advice", "created_at": iso(self.clock())}).model_dump()
        db.execute("INSERT INTO work_orders VALUES (?,?,NULL,?)", (order["work_order_id"], asset["asset_id"], canonical(order)))
        self._audit(db, "fixture_seeded", {"parts": len(self.catalog), "assets": 1, "work_orders": 1})

    def _audit(self, db, audit_event, details):
        db.execute("INSERT INTO audit(event_json) VALUES (?)", (canonical({**self._meta(), "event": audit_event, **details}),))
        safe = {key: value for key, value in details.items() if key in {
            "proposal_id", "work_order_id", "payload_hash", "generation_id", "decision",
            "parts", "assets", "work_orders"}}
        if "reason" in details:
            safe["reason_fingerprint"] = fingerprint(str(details["reason"]))
        # A corresponding committed event is emitted only after commit succeeds.
        event("mock.audit.staged", audit_event=audit_event, simulation=True, **safe)

    @_observed_store
    def search_parts(self, query):
        query = SearchPartsArgs(query=query).query
        with self._db(operation="search_parts") as db:
            parts = [PartRecord.model_validate(json.loads(row[0])).model_dump() for row in db.execute("SELECT record_json FROM parts ORDER BY part_id")]
        matched = [part for part in parts if query.casefold() in " ".join(str(part.get(key) or "") for key in
                   ("part_id", "warehouse_code", "manufacturer_code", "approved_product", "description")).casefold()]
        return SearchPartsResult.model_validate({**self._meta(), "status": "found" if matched else "no_matches",
                                                "query": query, "parts": matched}).model_dump()

    @_observed_store
    def get_stock(self, code):
        code = StockArgs(code=code).code
        with self._db(operation="get_stock") as db:
            parts = [PartRecord.model_validate(json.loads(row[0])).model_dump() for row in db.execute("SELECT record_json FROM parts")]
        matched = [part for part in parts if code in [part.get(key) for key in
                   ("part_id", "warehouse_code", "manufacturer_code", "approved_product")]]
        if len(matched) > 1:
            raise StoreError("ambiguous_part", "The exact part code is ambiguous")
        part = matched[0] if matched else None
        status = "unknown_part" if part is None else "unknown_stock" if part["stock_quantity"] is None else "out_of_stock" if part["stock_quantity"] == 0 else "in_stock"
        return StockResult.model_validate({**self._meta(), "status": status, "code": code, "part": part}).model_dump()

    @_observed_store
    def get_asset(self, asset_id):
        asset_id = AssetArgs(asset_id=asset_id).asset_id
        with self._db(operation="get_asset") as db:
            row = db.execute("SELECT record_json FROM assets WHERE asset_id=?", (asset_id,)).fetchone()
        return AssetResult.model_validate({**self._meta(), "status": "found" if row else "unknown_asset",
                                           "asset": json.loads(row[0]) if row else None}).model_dump()

    @_observed_store
    def list_work_orders(self, asset_id):
        asset_id = AssetArgs(asset_id=asset_id).asset_id
        with self._db(operation="list_work_orders") as db:
            found = db.execute("SELECT 1 FROM assets WHERE asset_id=?", (asset_id,)).fetchone()
            records = [json.loads(row[0]) for row in db.execute("SELECT record_json FROM work_orders WHERE asset_id=? ORDER BY work_order_id", (asset_id,))]
        return WorkOrdersResult.model_validate({**self._meta(), "status": "found" if found else "unknown_asset",
                                                "asset_id": asset_id, "work_orders": records}).model_dump()

    @_observed_store
    def get_work_order(self, work_order_id):
        work_order_id = WorkOrderArgs(work_order_id=work_order_id).work_order_id
        with self._db(operation="get_work_order") as db:
            row = db.execute("SELECT record_json FROM work_orders WHERE work_order_id=?", (work_order_id,)).fetchone()
        return WorkOrderResult.model_validate({**self._meta(), "status": "found" if row else "unknown_work_order",
                                               "work_order": json.loads(row[0]) if row else None}).model_dump()

    def _state_fingerprint(self, db, payload):
        row = db.execute("SELECT record_json FROM assets WHERE asset_id=?", (payload["asset_id"],)).fetchone()
        if not row:
            raise StoreError("unknown_asset", "The synthetic asset is unknown")
        asset = AssetRecord.model_validate(json.loads(row[0])).model_dump()
        parts = []
        for code in payload["warehouse_codes"]:
            row = db.execute("SELECT record_json FROM parts WHERE part_id=?", (code,)).fetchone()
            if not row:
                raise StoreError("unknown_part", "A requested warehouse part is unknown")
            part = PartRecord.model_validate(json.loads(row[0])).model_dump()
            if part["mapping_status"] != "mapped" or part["warehouse_code"] != code:
                raise StoreError("unmapped_part", "A verified warehouse mapping is required for CMMS parts")
            parts.append(part)
        return digest({"fixture_version": self.fixture_version, "asset": asset, "parts": parts})

    @_observed_store
    def propose(self, session_id, request_id, payload, generation_id, evidence_fingerprint, evidence):
        DecisionArgs(session_id=session_id, payload_hash="0" * 64, decision="approve")
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 100:
            raise StoreError("invalid_arguments", "A bounded request ID is required")
        payload = WorkOrderPayload.model_validate(payload).model_dump()
        gate = EvidenceGate.model_validate(evidence).model_dump()
        if not gate["allowed"] or gate["generation_id"] != generation_id or gate["fingerprint"] != evidence_fingerprint:
            raise StoreError("evidence_blocked", "Evidence policy or its binding does not authorize a proposal")
        if payload["evidence_dependent"] and (gate["basis"] != "document_evidence" or not gate["citations"]):
            raise StoreError("evidence_blocked", "Document-dependent drafts require verified supporting evidence")
        if not generation_id or not evidence_fingerprint:
            raise StoreError("invalid_arguments", "Generation and evidence bindings are required")
        payload_hash = digest(payload)
        now = self.clock()
        with self._db(write=True, operation="propose") as db:
            row = db.execute("SELECT proposal_json FROM proposals WHERE session_id=? AND request_id=?", (session_id, request_id)).fetchone()
            if row:
                existing = Proposal.model_validate(json.loads(row[0])).model_dump()
                if (existing["payload_hash"], existing["generation_id"], existing["evidence_fingerprint"]) != (payload_hash, generation_id, evidence_fingerprint):
                    raise StoreError("request_conflict", "This request already has a different immutable proposal")
                event("mock.proposal.replayed", proposal_id=existing["proposal_id"], simulation=True)
                return existing
            fingerprint = self._state_fingerprint(db, payload)
            proposal_id = "SIM-PROP-" + digest({"session": session_id, "request": request_id})[:24].upper()
            proposal = Proposal.model_validate({**self._meta(), "proposal_id": proposal_id,
                "session_id": session_id, "request_id": request_id, "tool": "cmms.create_work_order",
                "payload": payload, "payload_hash": payload_hash, "generation_id": generation_id,
                "evidence_fingerprint": evidence_fingerprint, "evidence": gate, "state_fingerprint": fingerprint,
                "effect": "Create one SIMULATED draft work order; no maintenance, reservation, purchase or real action is executed.",
                "status": "pending", "created_at": iso(now), "expires_at": iso(now + 600)}).model_dump()
            db.execute("INSERT INTO proposals VALUES (?,?,?,?,?)", (proposal_id, session_id, request_id, canonical(proposal), now + 600))
            self._audit(db, "proposal_created", {"proposal_id": proposal_id, "session_id": session_id,
                        "request_id": request_id, "payload_hash": payload_hash, "generation_id": generation_id})
            return proposal

    def _proposal(self, db, proposal_id):
        row = db.execute("SELECT proposal_json,expires_epoch FROM proposals WHERE proposal_id=?", (proposal_id,)).fetchone()
        if not row:
            raise StoreError("not_found", "The proposal is unknown")
        proposal = Proposal.model_validate(json.loads(row[0])).model_dump()
        if digest(proposal["payload"]) != proposal["payload_hash"]:
            raise StoreError("payload_tampered", "Stored proposal payload integrity check failed")
        return proposal, row[1]

    def _save_proposal(self, db, proposal):
        validated = Proposal.model_validate(proposal).model_dump()
        db.execute("UPDATE proposals SET proposal_json=? WHERE proposal_id=?", (canonical(validated), proposal["proposal_id"]))

    def _expire(self, db, proposal, expires):
        if proposal["status"] in {"pending", "approved"} and self.clock() >= expires:
            proposal["status"] = "expired"
            self._save_proposal(db, proposal)
            self._audit(db, "proposal_expired", {"proposal_id": proposal["proposal_id"]})
        return proposal

    @_observed_store
    def get_proposal(self, proposal_id):
        with self._db(write=True, operation="get_proposal") as db:
            proposal, expires = self._proposal(db, proposal_id)
            return self._expire(db, proposal, expires)

    def _authorize(self, proposal, session_id, payload_hash):
        if proposal["session_id"] != session_id:
            raise StoreError("session_mismatch", "This proposal belongs to a different session")
        if proposal["payload_hash"] != payload_hash:
            raise StoreError("payload_mismatch", "Approval must match the displayed exact payload hash")

    @_observed_store
    def record_decision(self, proposal_id, session_id, payload_hash, decision):
        args = DecisionArgs(session_id=session_id, payload_hash=payload_hash, decision=decision)
        error = None
        with self._db(write=True, operation="record_decision") as db:
            proposal, expires = self._proposal(db, proposal_id)
            self._authorize(proposal, args.session_id, args.payload_hash)
            self._expire(db, proposal, expires)
            if proposal["status"] in {"expired", "invalidated"}:
                error = StoreError(proposal["status"], "The proposal is no longer eligible for approval")
            elif proposal["decision"] is not None:
                if proposal["decision"] != decision:
                    error = StoreError("decision_conflict", "A persisted decision cannot be changed")
            else:
                proposal.update(status="approved" if decision == "approve" else "rejected", decision=decision, decision_at=iso(self.clock()))
                self._save_proposal(db, proposal)
                self._audit(db, "decision_recorded", {"proposal_id": proposal_id, "session_id": session_id,
                                                     "payload_hash": payload_hash, "decision": decision})
        if error:
            raise error
        return proposal

    @_observed_store
    def invalidate(self, proposal_id, reason):
        with self._db(write=True, operation="invalidate") as db:
            proposal, _ = self._proposal(db, proposal_id)
            if proposal["status"] in {"pending", "approved"}:
                proposal["status"] = "invalidated"
                self._save_proposal(db, proposal)
                self._audit(db, "proposal_invalidated", {"proposal_id": proposal_id, "reason": str(reason)[:500]})
            return proposal

    @_observed_store
    def execute_approved(self, proposal_id, session_id, payload_hash, generation_id, evidence_fingerprint):
        error = None
        result = None
        with self._db(write=True, operation="execute_approved") as db:
            proposal, expires = self._proposal(db, proposal_id)
            self._authorize(proposal, session_id, payload_hash)
            # Replaying an already committed transaction returns its original result.
            if proposal["status"] == "executed":
                event("mock.execution.replayed", proposal_id=proposal_id, work_order_id=proposal["result"]["work_order_id"], simulation=True)
                return WorkOrderRecord.model_validate(proposal["result"]).model_dump()
            self._expire(db, proposal, expires)
            if proposal["status"] != "approved" or proposal["decision"] != "approve":
                error = StoreError(proposal["status"], "Explicit unexpired approval is required before a simulated write")
            else:
                try:
                    current_state = self._state_fingerprint(db, proposal["payload"])
                except StoreError:
                    current_state = None
                if (proposal["generation_id"] != generation_id or proposal["evidence_fingerprint"] != evidence_fingerprint
                        or proposal["state_fingerprint"] != current_state):
                    proposal["status"] = "invalidated"
                    self._save_proposal(db, proposal)
                    self._audit(db, "proposal_invalidated", {"proposal_id": proposal_id, "reason": "generation, evidence or relevant mock state changed"})
                    error = StoreError("stale_proposal", "Generation, evidence or relevant mock state changed; a fresh proposal is required")
                else:
                    result = WorkOrderRecord.model_validate({**self._meta(),
                        "work_order_id": "SIM-WO-" + digest({"proposal": proposal_id})[:24].upper(),
                        "proposal_id": proposal_id, "status": "draft", "payload": proposal["payload"],
                        "description_source": "user_report_not_verified_maintenance_advice",
                        "created_at": iso(self.clock())}).model_dump()
                    db.execute("INSERT INTO work_orders VALUES (?,?,?,?)", (result["work_order_id"],
                        proposal["payload"]["asset_id"], proposal_id, canonical(result)))
                    proposal.update(status="executed", result=result)
                    self._save_proposal(db, proposal)
                    self._audit(db, "work_order_created", {"proposal_id": proposal_id, "session_id": session_id,
                        "work_order_id": result["work_order_id"], "payload_hash": payload_hash})
        if error:
            raise error
        return result

    @_observed_store
    def audit_events(self):
        with self._db(operation="audit_events") as db:
            return [json.loads(row[0]) for row in db.execute("SELECT event_json FROM audit ORDER BY event_id")]
