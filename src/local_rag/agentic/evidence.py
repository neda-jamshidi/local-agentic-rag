"""Pinned document identities and conservative Phase 4 action evidence.

No model is used for catalog construction or action authorization. Operational
facts remain simulated; an administrative user report is never source evidence.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from local_rag.core.artifacts import digest, file_sha256, read_json
from local_rag.pipeline import registry_for
from local_rag.references import StructuralRegistry, expand_dependencies
from local_rag.retrieval.service import RetrievalSnapshot


_PROCEDURAL = re.compile(
    r"\b(?:P-\d{2}|IO-\d{2}|LOTO|HACCP|SAFETY-POLICY)\b|"
    r"\b(?:procedur\w*|esegu\w*|passagg\w*|sostitu\w*|lubrific\w*|calibr\w*|regol\w*|smont\w*|rimont\w*|"
    r"rimuov\w*|serrag\w*|isolar\w*|riavvi\w*|bypass\w*|disattiv\w*|"
    r"replace\w*|lubricat\w*|calibrat\w*|adjust\w*|dismantl\w*|execute\w*|"
    r"tighten\w*|restart\w*|lockout)\b|\b(?:aprire|apri|apertura|open)\s+(?:dei\s+|i\s+)?(?:ripari|guards)\b|"
    r"\b\d+(?:[.,]\d+)?\s*(?:Nm|°C|bar)\b",
    re.IGNORECASE,
)


def _inside(root: Path, path: Path) -> Path:
    path = path.resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Pinned source must stay inside the current local project")
    return path


def _verified_context(root: Path, *, generation_id: str | None = None):
    root = Path(root).resolve(strict=True)
    registry = registry_for(root)
    snapshot = RetrievalSnapshot(registry, generation_id=generation_id)
    structural = StructuralRegistry(root, snapshot)
    generation = snapshot.generation
    definition_hash = digest({"versions": generation["versions"], "config": generation["config"],
                              "chunks": snapshot.chunks, "artifact_dir": generation["artifact_dir"]})
    if definition_hash != generation["definition_hash"]:
        raise ValueError("Generation contents differ from their recorded fingerprint")
    manifest = {item["document_id"]: item for item in read_json(root / "config/corpus.json")["documents"]}
    sources = []
    for alias, document in sorted(structural.documents.items()):
        reviewed = manifest.get(alias, {}).get("expected_sha256") == document["sha256"]
        if not reviewed and (document.get("metadata") or {}).get("ingestion_profile") != "admin":
            raise ValueError("Pinned document differs from the reviewed corpus manifest")
        source = _inside(root, Path(document["source_path"]))
        if file_sha256(source) != document["sha256"]:
            kind = "DOCX" if source.suffix.lower() == ".docx" else "PDF"
            raise ValueError(f"Pinned {kind} bytes differ from the registered source hash")
        extraction = next(item for item in registry.get_extractions(document["version_id"])
                          if item["extraction_id"] == document["extraction_id"])
        extracted = {key: value for key, value in extraction.items() if key not in {"extraction_id", "recorded_at"}}
        if digest(extracted) != extraction["extraction_id"]:
            raise ValueError("Pinned extraction differs from its recorded hash")
        path = _inside(root, root / "data/extracted" / snapshot.generation_id / f"{alias}.json")
        artifact = read_json(path)
        if (artifact["version_id"] != document["version_id"]
                or artifact["sha256"] != document["sha256"]
                or any(artifact.get(key) != value for key, value in extracted.items())):
            raise ValueError("Stored extraction artifact differs from the pinned registry extraction")
        sources.append({"document_id": alias, "version_id": document["version_id"],
                        "sha256": document["sha256"], "extraction_id": extraction["extraction_id"],
                        "extraction_file_sha256": file_sha256(path)})
    original_review_current = bool(structural.reviewed_versions) and all(snapshot.generation["versions"].get(alias) == version
                                  for alias, version in structural.reviewed_versions.items())
    catalog_review_current = bool(structural.definition.get("catalog_mappings")) and all(
        snapshot.generation["versions"].get(unit["document_id"]) == structural.reviewed_versions.get(unit["document_id"])
        for mapping in structural.definition.get("catalog_mappings", [])
        for unit in [structural.units[mapping["unit_id"]]])
    identity = {"generation_id": snapshot.generation_id, "generation_definition_hash": definition_hash,
                "reference_registry_sha256": file_sha256(root / "config/references.json"),
                "corpus_manifest_sha256": file_sha256(root / "config/corpus.json"), "sources": sources}
    if generation_id is None and (registry.get_active_generation() or {}).get("generation_id") != snapshot.generation_id:
        raise ValueError("Active generation changed during evidence verification")
    # These review labels are derived from the already-bound versions. Keep
    # them outside the fingerprint so an unchanged original corpus preserves
    # pre-Admin pending approval identities across the software upgrade.
    return snapshot, structural, {**identity, "fingerprint": digest(identity),
                                  "original_review_current": original_review_current,
                                  "catalog_review_current": catalog_review_current,
                                  "unreviewed_document_ids": sorted(structural.unreviewed_documents)}


def current_evidence(root: Path) -> dict:
    """Verify active local source bytes and return the approval binding identity."""
    from local_rag.core.bootstrap import EMPTY_GENERATION, ensure_workspace
    ensure_workspace(root)
    if registry_for(Path(root)).get_active_generation() is None:
        return {"generation_id": EMPTY_GENERATION, "fingerprint": digest({"state": "no_active_corpus"}),
                "corpus_ready": False, "original_review_current": False, "catalog_review_current": False,
                "sources": [], "unreviewed_document_ids": []}
    return {**_verified_context(root)[2], "corpus_ready": True}


def _provenance(document: dict, block: dict, row_index: int | None = None) -> dict:
    text = block["text"] if row_index is None else " | ".join(block["rows"][row_index - 1])
    if text not in block["text"]:
        raise ValueError("Catalog identity does not occupy an exact source span")
    return {"document_id": document["document_id"], "version_id": document["version_id"],
            "sha256": document["sha256"], "page": block["page"], "table": block.get("table_id"),
            "row_index": row_index, "block_id": block["block_id"], "source_text": text}


def _catalog(structural: StructuralRegistry) -> list[dict]:
    """Read operator-reviewed column mappings from private reference metadata.

    No part identities or manufacturer records are bundled with the application.
    Each configured table unit must belong to its exact reviewed source version.
    """
    items = []
    for mapping in structural.definition.get("catalog_mappings", []):
        unit = structural.units[mapping["unit_id"]]
        alias = unit["document_id"]
        document = structural.documents[alias]
        if structural.reviewed_versions.get(alias) != document["version_id"]:
            raise ValueError("Catalog source version requires explicit review")
        columns = mapping["columns"]
        for block in structural.resolve_unit(mapping["unit_id"]):
            if block.get("kind") != "table":
                raise ValueError("Catalog mappings must resolve a reviewed table")
            headers = block["headers"]
            for field, column in columns.items():
                if field not in {"warehouse_code", "manufacturer_code", "approved_product", "description"} or column not in headers:
                    raise ValueError("Catalog field or source column is not valid")
            selected_row_index = block.get("selected_row_index")
            rows = ([(selected_row_index + 1, block["selected_row"])]
                    if selected_row_index is not None else enumerate(block["rows"], 1))
            for number, row in rows:
                values = {field: row[headers.index(column)] for field, column in columns.items()}
                warehouse = values.get("warehouse_code") or None
                manufacturer = values.get("manufacturer_code") or None
                if not (warehouse or manufacturer) or not values.get("description"):
                    raise ValueError("Reviewed catalog rows require identity and description")
                items.append({"part_id": warehouse or manufacturer, "warehouse_code": warehouse,
                              "manufacturer_code": manufacturer, "approved_product": values.get("approved_product"),
                              "description": values["description"], "mapping_status": "mapped" if warehouse else "unmapped",
                              "identity_provenance": [_provenance(document, block, number)]})
    if len({item["part_id"] for item in items}) != len(items):
        raise ValueError("Reviewed catalog identities must be unique")
    return items


def build_catalog(root: Path) -> list[dict]:
    """Build only explicitly reviewed local identities; an empty clone has none.

    Uploads do not invent stock identities or approve arbitrary table mappings.
    Existing synthetic stock remains persisted separately from source identity.
    """
    if not current_evidence(root)["corpus_ready"]:
        return []
    _, structural, identity = _verified_context(root)
    if not structural.definition.get("catalog_mappings"):
        return []
    if identity["catalog_review_current"]:
        return _catalog(structural)
    raise ValueError("Configured catalog mappings no longer match their reviewed source versions")


def _citation(unit: dict) -> dict:
    return {key: unit[key] for key in ("evidence_id", "document_id", "version_id", "sha256",
                                     "filename", "revision", "pages", "block_ids", "source_segments",
                                     "document_format", "locations", "authority_review_status") if key in unit}


def assess_work_order(root: Path, payload: dict[str, Any]) -> dict:
    """Gate a simulated draft without authorizing any physical intervention.

    Source-dependent drafts require complete, non-conflicting, unconditional
    nonprocedural evidence. The prototype does not verify real qualifications,
    permits, production formats, or machine state; procedural drafts fail closed.
    """
    identity = current_evidence(root)
    if not identity["corpus_ready"]:
        return {"allowed": False, "basis": "missing_corpus", "generation_id": identity["generation_id"],
                "fingerprint": identity["fingerprint"], "citations": [],
                "reasons": ["No active verified corpus is available. Configure and review local evidence before creating proposals."],
                "limitations": ["No source evidence, stock reservation or operational authorization is inferred."]}
    snapshot, structural, identity = _verified_context(root)
    result = {"allowed": False, "basis": "document_evidence" if payload.get("evidence_dependent") else "user_report",
              "reasons": [], "citations": [], "generation_id": identity["generation_id"],
              "fingerprint": identity["fingerprint"],
              "limitations": ["SIMULATED administrative draft only; no maintenance execution, reservation, or operational authorization.",
                              "User-report text remains unverified user input, not a documented finding."]}
    codes = payload.get("warehouse_codes", [])
    catalog = ({item["warehouse_code"]: item for item in _catalog(structural) if item["warehouse_code"]}
               if identity["catalog_review_current"] else {})
    if codes and not identity["catalog_review_current"]:
        result["reasons"].append("The active source revision differs from the reviewed local catalog; a new identity review is required before source-dependent part use.")
    if not isinstance(codes, list) or any(not isinstance(code, str) or code not in catalog for code in codes):
        result["reasons"].append("A requested part lacks a verified warehouse mapping; unknown/OEM-only identifiers cannot enter CMMS parts.")
    else:
        result["part_identity_provenance"] = [catalog[code] for code in codes]
        if codes:
            result["limitations"].append("Warehouse identifiers are user-requested parts; no suitability, available stock, or reservation is inferred.")
    text = "\n".join(str(payload.get(key) or "") for key in ("title", "user_report"))
    procedural = bool(_PROCEDURAL.search(text))
    if not payload.get("evidence_dependent"):
        if procedural:
            result["reasons"].append("The proposed text requests procedure-dependent work; select evidence-dependent review instead of administrative intake.")
        result["allowed"] = not result["reasons"]
        return result
    question = payload.get("evidence_question")
    if not isinstance(question, str) or not question.strip():
        result["reasons"].append("A source-dependent proposal requires an explicit evidence question.")
        return result
    if not identity["original_review_current"]:
        result["reasons"].append("An original reviewed source revision was superseded; authority and dependencies require review before evidence-dependent actions.")
    # Check the requested evidence and the action text independently: a harmless
    # evidence question cannot conceal a conflicting action in the title/report.
    checks = []
    for label, query in (("evidence_question", question), ("proposal_scope", text)):
        ranked = snapshot.retrieve(query, method="lexical", top_k=8)["results"]
        expansion = expand_dependencies(Path(root), snapshot, query, ranked)
        checks.append({"scope": label, "roots": expansion["roots"], "coverage": expansion["coverage"],
                       "missing": expansion["missing"], "conflicts": expansion["conflicts"],
                       "conditions": expansion["conditions"], "policy_status": expansion["policy"]["status"]})
        if not expansion["roots"] or not expansion["evidence"]:
            result["reasons"].append(f"{label}: no supported structural source entry was resolved.")
        if not expansion["coverage"]["complete_structural_expansion"] or expansion["missing"]:
            result["reasons"].append(f"{label}: mandatory evidence is missing or expansion is incomplete.")
        if expansion["conflicts"]:
            result["reasons"].append(f"{label}: conflicting mandatory source requirements remain unresolved.")
        if expansion["conditions"]:
            result["reasons"].append(f"{label}: conditional prerequisites cannot be verified by the simulated tools.")
        if expansion["policy"].get("authority_review_status") == "unreviewed_upload":
            result["reasons"].append(f"{label}: uploaded document authority and dependencies have not been reviewed for operational actions.")
        if expansion["intent"]["procedural_request"] or _PROCEDURAL.search(query):
            result["reasons"].append(f"{label}: the prototype cannot certify qualifications, permits, or a complete executable procedure.")
        result["citations"].extend(_citation(unit) for unit in expansion["evidence"])
    result["checks"] = checks
    result["citations"] = list({item["evidence_id"]: item for item in result["citations"]}.values())
    result["reasons"] = list(dict.fromkeys(result["reasons"]))
    result["allowed"] = not result["reasons"]
    return result


def document_qa(root: Path, question: str, output_dir: Path, *, use_qwen: bool = False,
                cache_only: bool = False) -> dict:
    """Run the existing RAG pipeline, returning only its verified display result."""
    from local_rag.model_validation import run_model_rag

    if type(use_qwen) is not bool or type(cache_only) is not bool:
        raise ValueError("Qwen and cache switches must be explicit booleans")
    root = Path(root).resolve(strict=True)
    output_dir = Path(output_dir).resolve()
    if not output_dir.is_relative_to(root):
        raise ValueError("RAG artifacts must stay inside the current local project")
    before = current_evidence(root)
    if not before["corpus_ready"]:
        return {"status": "complete", "generation_id": before["generation_id"], "qwen_requested": use_qwen,
                "generation_skipped": "No active document corpus", "answer": {
                    "status": "abstained", "mode": "setup_required", "generated": False, "complete": False,
                    "operational": False, "answer_it": "Nessun documento locale è attivo. Carica un PDF o DOCX in Gestione documenti, configura i modelli locali e attiva esplicitamente l’indice verificato.",
                    "citations": [], "excerpts": [], "limitations": ["No document evidence is available; no answer or procedure can be verified."],
                    "escalation": []}}
    result = run_model_rag(root, question, output_dir, model_alias="qwen3",
                           extractive_only=not use_qwen, cache_only=cache_only,
                           rerank=False, generation_id=before["generation_id"])
    if current_evidence(root)["fingerprint"] != before["fingerprint"]:
        raise ValueError("Source evidence changed during document QA")
    if result.get("answer", {}).get("generated") is not False:
        raise ValueError("Phase 4 cannot release an unverified generated maintenance answer")
    fields = ("status", "answer", "generation_id", "end_to_end_seconds", "query_embedding_cache",
              "generation_skipped", "contained_generation_error")
    return {**{key: result.get(key) for key in fields},
            "rag_artifact_dir": str(output_dir.relative_to(root)), "qwen_requested": use_qwen}
