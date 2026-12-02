"""Bounded expansion of privately reviewed, version-pinned source relationships.

No document identities, answers, authority rules or escalation roles are bundled.
Uploaded sources never inherit reviewed relationships from other source versions.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

from .registry import StructuralRegistry


def _unique(items):
    return list(dict.fromkeys(items))


def _entry_supported(question: str, chunk: dict) -> bool:
    """A lexical entry cue, not a relevance, truth or safety certificate."""
    ignored = {"come", "cosa", "quale", "quali", "quanto", "quanti", "quando", "dove", "della", "delle", "dello", "degli",
               "prima", "dopo", "devo", "deve", "fare", "faccio", "procedo", "procedura", "passaggi", "passi", "informazioni",
               "manutenzione", "macchina", "linea", "domanda", "vorrei", "sapere", "documenti", "please", "what", "which", "when",
               "where", "does", "should", "would", "could", "about", "maintenance", "machine", "procedure", "instructions"}
    words = re.findall(r"[^\W_]+(?:[-.][^\W_]+)*", question.casefold())
    candidates = {word for word in words if word not in ignored and (len(word) >= 4 or word.isdigit() and len(word) >= 3)}
    source = (str(chunk.get("heading") or "") + " " + str(chunk.get("procedure_heading") or "") + " " + chunk["text"]).casefold()
    source_words = set(re.findall(r"[^\W_]+(?:[-.][^\W_]+)*", source))
    matched = {word for word in candidates if word in source_words or (len(word) >= 6 and any(w.startswith(word[:5]) for w in source_words))}
    return len(matched) >= 2 or any(len(word) >= 7 for word in matched)


def _literal_present(question, value):
    return isinstance(value, str) and bool(value.strip()) and bool(re.search(
        r"(?<![\w-])" + re.escape(value) + r"(?![\w-])", question, re.IGNORECASE))


def _strings(value, label, *, allow_empty=False):
    if not isinstance(value, list) or (not value and not allow_empty) or any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"{label} must contain explicit nonempty string identifiers")
    return value


def _intent(question):
    text = question.casefold()
    procedural = bool(re.search(r"proced|passagg|passi|sostitu|cambi|aprire|apr[oi]|ripar[oi]|guard|isol|loto|\bcome\b|\bhow\b|replace|steps|cosa.*fare", text))
    if re.search(r"ogni quanto|frequenz|quale prodotto|che prodotto|how often", text) and not re.search(r"proced|passagg|passi|steps", text):
        procedural = False
    kind = "ranked_entry"
    if re.search(r"aprire.*ripar|apr[oi].*ripar|open.*guard|isolament|\bloto\b|lockout", text):
        kind, procedural = "hazardous_access", True
    elif re.search(r"\bdpi\b|\bppe\b|protezion.*individual|protective equipment", text):
        kind, procedural = "protective_equipment", False
    elif re.search(r"avvis|notific|comunic|notify|inform", text):
        kind, procedural = "communication", False
    elif re.search(r"allarm|alarm|fault code|codice guasto", text):
        kind = "alarm"
    identifiers = _unique(re.findall(r"\b[A-Z][A-Z0-9]{0,15}-\d+(?:-[A-Z0-9]+)*\b", question.upper()))
    return {"kind": kind, "procedural_request": procedural, "alarm_codes": identifiers if kind == "alarm" else [],
            "selection_basis": "pinned ranked source blocks, explicit structure IDs and privately reviewed entry rules"}


def select_roots(question: str, ranked_chunks: list[dict], registry: StructuralRegistry) -> tuple[list[str], dict]:
    intent = _intent(question)
    supported = [chunk for chunk in ranked_chunks if _entry_supported(question, chunk)]
    named_uploads = {alias for alias in registry.unreviewed_documents if _literal_present(question, alias)}
    uploaded = [chunk for chunk in supported if chunk["document_id"] in registry.unreviewed_documents
                and (not named_uploads or chunk["document_id"] in named_uploads)]
    if uploaded and (named_uploads or supported[0]["document_id"] in registry.unreviewed_documents):
        alias = uploaded[0]["document_id"]
        roots = _unique(registry.upload_units[block_id]
                        for chunk in uploaded if chunk["document_id"] == alias
                        for block_id in chunk["block_ids"] if block_id in registry.upload_units)
        return roots, {**intent, "kind": "uploaded_document", "requested_information_kind": intent["kind"],
                       "authority_review_status": "unreviewed_upload",
                       "selection_basis": "ranked uploaded source blocks; no inherited reviewed relationships"}
    explicit = []
    for unit_id, unit in registry.units.items():
        if unit.get("review_status") == "unreviewed_upload":
            continue
        selector = unit.get("selector") or {}
        aliases = unit.get("aliases", [])
        _strings(aliases, "Unit aliases", allow_empty=True)
        identifiers = [unit_id, *aliases, selector.get("procedure_id"), selector.get("table_id")]
        if any(_literal_present(question, identifier) for identifier in identifiers):
            explicit.append(unit_id)
    configured = []
    for rule in registry.definition.get("entry_rules", []):
        terms = _strings(rule.get("match_terms", []), "Entry-rule terms", allow_empty=True)
        kinds = _strings(rule.get("intent_kinds", []), "Entry-rule intents", allow_empty=True)
        roots = _strings(rule.get("root_units"), "Entry-rule roots")
        if not terms and not kinds:
            raise ValueError("An entry rule needs terms and/or information intents")
        if (not terms or any(_literal_present(question, term) for term in terms)) and (not kinds or intent["kind"] in kinds):
            configured.extend(roots)
    if explicit or configured:
        return _unique([*explicit, *configured]), {**intent, "selection_basis": "explicit source structure or privately reviewed entry rule"}
    roots = []
    for chunk in supported:
        if chunk["document_id"] not in registry.reviewed_documents:
            continue
        for unit_id, unit in registry.units.items():
            if unit.get("document_id") == chunk["document_id"] and unit.get("review_status") != "unreviewed_upload":
                resolved_ids = {block["block_id"] for block in registry.resolve_unit(unit_id)}
                if resolved_ids.intersection(chunk["block_ids"]):
                    roots.append(unit_id)
    roots = _unique(roots)
    return roots, intent if roots else {**intent, "kind": intent["kind"] if intent["kind"] != "ranked_entry" else "no_supported_entry",
                                        "selection_basis": "no supported source entry found"}


def expand_dependencies(root: Path, snapshot, question: str, ranked_chunks: list[dict], config: dict | None = None) -> dict:
    config = config or {}
    registry = StructuralRegistry(root, snapshot, definition=config.get("registry_definition"))
    max_hops = int(config.get("max_hops", config.get("dependency_max_hops", 6)))
    max_units = int(config.get("max_units", config.get("dependency_max_units", 40)))
    if not 0 <= max_hops <= 20 or not 1 <= max_units <= 200:
        raise ValueError("Invalid structural expansion limits")
    roots, intent = select_roots(question, ranked_chunks, registry)
    if config.get("root_units") is not None:
        roots = _strings(config["root_units"], "Explicit roots", allow_empty=True)
        intent = {**intent, "selection_basis": "explicit reviewed structural entry", "procedural_request": config.get("procedural_request", True)}
    upload_roots = [unit for unit in roots if registry.units.get(unit, {}).get("review_status") == "unreviewed_upload"]
    if upload_roots and len(upload_roots) != len(roots):
        raise ValueError("Uploaded and reviewed dependency roots cannot be implicitly combined")
    uploaded_scope = bool(upload_roots)
    if uploaded_scope:
        intent = {**intent, "kind": "uploaded_document", "authority_review_status": "unreviewed_upload"}
    for chunk in ranked_chunks:
        if chunk.get("generation_id", snapshot.generation_id) != snapshot.generation_id or chunk["version_id"] != snapshot.generation["versions"].get(chunk["document_id"]):
            raise ValueError("Ranked evidence does not belong to the pinned source snapshot")
    outgoing = defaultdict(list)
    for edge in registry.edges:
        outgoing[edge["from"]].append(edge)
    visited, ordered_units, traversed, missing, conditions, cycles, truncated = set(), [], [], [], [], [], []
    optional_missing = []

    def mark_missing(unit_id, reason, *, evidence_ids=None):
        if not any(row["unit_id"] == unit_id and row["reason"] == reason for row in missing):
            definition = registry.units.get(unit_id, {})
            missing.append({"unit_id": unit_id, "description": definition.get("description", unit_id),
                            "reason": reason, "mandatory": True, "source_evidence_ids": evidence_ids or []})

    def reviewed_ids(unit_id, selector=None):
        unit = registry.units.get(unit_id, {})
        if unit_id not in ordered_units or unit.get("document_id") not in registry.reviewed_documents:
            return []
        return registry.source_evidence_ids(unit_id, selector)

    def visit(unit_id, depth, path):
        if unit_id in path:
            cycles.append({"path": [*path, unit_id], "kind": "mandatory_dependency_cycle"})
            return
        if unit_id in visited:
            return
        if depth > max_hops or len(visited) >= max_units:
            truncated.append({"unit_id": unit_id, "depth": depth, "reason": "max_hops" if depth > max_hops else "max_units"})
            return
        visited.add(unit_id)
        blocks = registry.resolve_unit(unit_id)
        if not blocks:
            mark_missing(unit_id, registry.units.get(unit_id, {}).get("reason", "No matching structural evidence in the pinned source"))
            return
        ordered_units.append(unit_id)
        for original in outgoing[unit_id]:
            edge = dict(original)
            edge["source_evidence_ids"] = registry.source_evidence_ids(unit_id, edge.get("source_selector"))
            if not edge["source_evidence_ids"]:
                mark_missing(unit_id, "Dependency source provenance could not be resolved")
            if edge.get("basis"):
                basis = edge["basis"]
                edge["basis_evidence_ids"] = registry.source_evidence_ids(basis["unit"], basis.get("selector"))
                if not edge["basis_evidence_ids"]:
                    mark_missing(basis["unit"], "Dependency applicability provenance could not be resolved")
            edge["source_version_id"] = snapshot.generation["versions"][registry.units[unit_id]["document_id"]]
            target = registry.units.get(edge["to"], {})
            edge["target_version_id"] = snapshot.generation["versions"].get(target.get("document_id"))
            if edge.get("mode") == "procedural" and not intent["procedural_request"]:
                edge["resolution_status"] = "deferred_nonprocedural_scope"
                traversed.append(edge)
                continue
            if edge.get("condition"):
                conditions.append({"edge_id": edge["edge_id"], "condition": edge["condition"],
                                   "status": "preserved_not_assumed", "source_evidence_ids": edge["source_evidence_ids"],
                                   "basis_evidence_ids": edge.get("basis_evidence_ids", []),
                                   "ordering_role": edge.get("ordering_role", "source_dependency")})
            if not edge.get("follow", True):
                edge["resolution_status"] = "backreference_not_executed" if target.get("available", True) else "external_reference_unavailable"
                if target.get("available") is False:
                    optional_missing.append({"unit_id": edge["to"], "description": target.get("description"),
                                             "reason": target.get("reason"), "mandatory": False, "source_evidence_ids": edge["source_evidence_ids"]})
                traversed.append(edge)
                continue
            edge["resolution_status"] = "resolved" if registry.resolve_unit(edge["to"]) else "missing"
            edge["target_evidence_ids"] = registry.source_evidence_ids(edge["to"]) if edge["resolution_status"] == "resolved" else []
            traversed.append(edge)
            visit(edge["to"], depth + 1, [*path, unit_id])

    for unit_id in roots:
        visit(unit_id, 0, [])

    def applies(item):
        when = item.get("when_any_units", [])
        _strings(when, "Policy applicability units", allow_empty=True)
        return bool(ordered_units) and (not when or bool(visited.intersection(when)))

    active_conflicts, active_escalations = [], []
    precedence = registry.definition.get("safety_precedence")
    if precedence is not None and not isinstance(precedence, dict):
        raise ValueError("Safety precedence requires reviewed source metadata")
    if ordered_units and not uploaded_scope:
        for unit_id in _strings(registry.definition.get("policy_units", []), "Policy units", allow_empty=True):
            visit(unit_id, 0, [])
        if precedence:
            if not isinstance(precedence.get("source_unit"), str) or not isinstance(precedence.get("text"), str):
                raise ValueError("Safety precedence requires a source unit and statement")
            visit(precedence["source_unit"], 0, [])
        pending = list(registry.definition.get("conflicts", []))
        while pending:
            newly_active = [item for item in pending if applies(item)]
            if not newly_active:
                break
            for item in newly_active:
                pending.remove(item)
                if item.get("status", "unresolved") != "unresolved" or not isinstance(item.get("conflict_id"), str):
                    raise ValueError("Only explicit unresolved reviewed conflicts are supported")
                source_units = _strings(item.get("source_units"), "Conflict source units")
                if not isinstance(item.get("governing_unit"), str) or not item["governing_unit"]:
                    raise ValueError("A conflict requires its governing source unit")
                for unit_id in _unique([*source_units, item["governing_unit"]]):
                    visit(unit_id, 0, [])
                active_conflicts.append(item)
        for item in registry.definition.get("substitutions", []):
            if item["applies_when_unit"] in visited:
                for field in ("source_unit", "replaces_unit", "replacement_unit"):
                    visit(item[field], 0, [])
        flags = {"conflict": bool(active_conflicts), "missing": bool(missing), "truncated": bool(truncated), "cycles": bool(cycles), "always": True}
        for item in registry.definition.get("escalation", []):
            triggers = _strings(item.get("on", ["conflict", "missing", "truncated", "cycles"]), "Escalation triggers")
            if any(trigger not in flags for trigger in triggers):
                raise ValueError("Unknown escalation trigger")
            if applies(item) and any(flags[trigger] for trigger in triggers):
                if not isinstance(item.get("source_unit"), str) or not isinstance(item.get("role"), str) or not isinstance(item.get("reason"), str):
                    raise ValueError("Escalation requires a reviewed source unit, role and reason")
                visit(item["source_unit"], 0, [])
                active_escalations.append(item)

    evidence_by_id, unit_evidence = {}, {}
    for unit_id in ordered_units:
        unit_evidence[unit_id] = []
        for block in registry.resolve_unit(unit_id):
            evidence = registry.evidence_for_block(unit_id, block)
            identifier = evidence["evidence_id"]
            unit_evidence[unit_id].append(identifier)
            if unit_id in roots and evidence["priority"] != "safety":
                evidence["priority"] = "root"
            if identifier in evidence_by_id:
                evidence_by_id[identifier]["unit_ids"] = _unique([*evidence_by_id[identifier]["unit_ids"], unit_id])
                if evidence["priority"] == "safety":
                    evidence_by_id[identifier]["priority"] = "safety"
            else:
                evidence_by_id[identifier] = evidence
            if uploaded_scope:
                for reference in block.get("references", []):
                    missing.append({"unit_id": unit_id, "description": reference.get("text") or reference.get("target_id") or str(reference),
                                    "reason": "Uploaded reference has not been reviewed or resolved",
                                    "mandatory": True, "review_status": "unresolved_upload_reference", "source_evidence_ids": [identifier]})
    substitutions = []
    if not uploaded_scope:
        for item in registry.definition.get("substitutions", []):
            if item["applies_when_unit"] in visited:
                substitution = {**item,
                                "source_evidence_ids": reviewed_ids(item["source_unit"], {"step_numbers": [item["source_step"]]}),
                                "replaced_evidence_ids": reviewed_ids(item["replaces_unit"], {"step_numbers": item["replaces_steps"]}),
                                "replacement_evidence_ids": reviewed_ids(item["replacement_unit"], {"step_numbers": item["replacement_steps"]})}
                complete = all(substitution[field] for field in ("source_evidence_ids", "replaced_evidence_ids", "replacement_evidence_ids"))
                substitution["provenance_complete"] = complete
                substitutions.append(substitution)
                if not complete:
                    mark_missing(item["replacement_unit"], "Reviewed substitution provenance is incomplete")
                    continue
                for identifier in substitution["replaced_evidence_ids"]:
                    if identifier in evidence_by_id:
                        evidence_by_id[identifier]["superseded_for_execution"] = True
                        evidence_by_id[identifier]["replacement_evidence_ids"] = substitution["replacement_evidence_ids"]
        for item in registry.definition.get("conditions", []):
            if item["unit"] in visited:
                ids = reviewed_ids(item["unit"], {"step_numbers": [item["source_step"]]})
                conditions.append({**item, "status": "preserved_not_assumed", "source_evidence_ids": ids})
                if not ids:
                    mark_missing(item["unit"], "Reviewed condition provenance is incomplete")
    conflicts = []
    for item in active_conflicts:
        units = _unique([*item["source_units"], item["governing_unit"]])
        resolved = {unit: reviewed_ids(unit) for unit in units}
        complete = all(resolved.values())
        for unit, ids in resolved.items():
            if not ids:
                mark_missing(unit, "Reviewed conflict source or governing provenance is unavailable")
        identifiers = _unique(identifier for ids in resolved.values() for identifier in ids)
        governing = registry.units.get(item["governing_unit"], {}).get("document_id") if complete else "not established"
        conflicts.append({"conflict_id": item["conflict_id"], "status": "unresolved",
                          "description": item.get("description", "Unresolved reviewed source conflict") if complete else "Configured conflict requires review; complete supporting evidence is unavailable.",
                          "evidence_ids": identifiers, "governing_source": governing, "provenance_complete": complete,
                          "resolution": "withhold_executable_procedure_and_escalate"})
        for identifier in identifiers:
            if identifier in evidence_by_id:
                evidence_by_id[identifier]["conflict_evidence"] = True
    safety_precedence = "Not established: no verified reviewed authority configuration is available."
    if precedence and not uploaded_scope and ordered_units:
        ids = reviewed_ids(precedence["source_unit"], precedence.get("selector"))
        if ids:
            safety_precedence = precedence["text"]
        else:
            mark_missing(precedence["source_unit"], "Reviewed safety-precedence source is unavailable")
    escalation = []
    for item in active_escalations:
        ids = reviewed_ids(item["source_unit"], item.get("selector"))
        if ids:
            escalation.append({"role": item["role"], "reason": item["reason"], "source_evidence_ids": ids})
        else:
            mark_missing(item["source_unit"], "Reviewed escalation source is unavailable")
    limitations = []
    if uploaded_scope:
        limitations.append("Documento caricato: autorità, applicabilità e dipendenze non revisionate; nessuna precedenza viene ereditata.")
    if missing:
        limitations.append("Riferimenti obbligatori mancanti o non verificati: " + ", ".join(_unique(item["description"] for item in missing)) + ".")
    if truncated:
        limitations.append("Espansione incompleta: raggiunto un limite di profondità o di unità strutturali.")
    if cycles:
        limitations.append("Una dipendenza obbligatoria contiene un ciclo; non è disponibile una sequenza eseguibile verificata.")
    if conflicts:
        limitations.append("Conflitto tra fonti revisionate: non inventare una soluzione né omettere requisiti; occorre revisione umana.")
    if intent["alarm_codes"]:
        limitations.append("Le possibili cause documentate non costituiscono una diagnosi confermata; qualifiche e prerequisiti restano necessari.")
    if not ordered_units:
        limitations.append("Non è stata identificata evidenza strutturale verificabile per la richiesta.")
    status = "conflict" if conflicts else "abstained" if not ordered_units or (uploaded_scope and intent["procedural_request"]) else "partial" if missing or truncated or cycles or uploaded_scope else "answered"
    if status == "answered" and (intent["alarm_codes"] or intent["procedural_request"]):
        status = "partial"
    if intent["procedural_request"] and ordered_units:
        limitations.append("La sintesi documentale non certifica una procedura completa né autorizza l'esecuzione di un intervento.")
    if (conflicts or missing or truncated or cycles) and not escalation:
        limitations.append("È necessaria una verifica umana; nessun referente di escalation è stato verificato nelle fonti configurate.")
    context_by_id = {}
    for evidence in evidence_by_id.values():
        for view in registry.context_views(evidence):
            identifier = view["evidence_id"]
            if identifier not in context_by_id:
                context_by_id[identifier] = view
                continue
            existing = context_by_id[identifier]
            existing["unit_ids"] = _unique([*existing["unit_ids"], *view["unit_ids"]])
            for key in ("parent_table_evidence_id", "row_index", "parent_table_row_count", "table_headers", "table_caption", "view_kind"):
                if key in view:
                    existing[key] = view[key]
            priority_order = {"safety": 0, "root": 1, "dependency": 2}
            if priority_order[view["priority"]] < priority_order[existing["priority"]]:
                existing["priority"] = view["priority"]
            if view.get("conflict_evidence"):
                existing["conflict_evidence"] = True
    context_evidence = list(context_by_id.values())
    return {"registry_id": registry.definition["registry_id"], "generation_id": snapshot.generation_id,
            "versions": snapshot.generation["versions"], "question": question, "intent": intent,
            "roots": roots, "resolved_units": ordered_units, "evidence": list(evidence_by_id.values()),
            "context_evidence": context_evidence,
            "context_representation": "Canonical full tables and exact header/row views retain their pinned source provenance.",
            "edges": traversed, "missing": missing, "external_references": optional_missing,
            "conflicts": conflicts, "conditions": conditions, "substitutions": substitutions,
            "procedure_sequences": [{"unit_id": unit, "evidence_ids": ids,
                                     "order": "original physical page and source block order", "execution_authorized": False}
                                    for unit, ids in unit_evidence.items()],
            "limits": {"max_hops": max_hops, "max_units": max_units, "truncated": truncated, "cycles": cycles},
            "coverage": {"resolved_units": len(ordered_units), "visited_units": len(visited), "missing_mandatory_units": len(missing),
                         "source_blocks": len(evidence_by_id), "context_evidence_units": len(context_evidence),
                         "complete_structural_expansion": not(missing or truncated or cycles)},
            "policy": {"status": status, "allow_procedure": False, "answer_scope": "bounded_document_summary",
                       "authority_review_status": "unreviewed_upload" if uploaded_scope else "reviewed_configuration",
                       "safety_precedence": safety_precedence, "limitations": limitations, "escalation": escalation,
                       "rule": "Never present incomplete, conflicting or unreviewed evidence as a complete executable procedure."}}
