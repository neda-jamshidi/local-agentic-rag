"""Verified descriptive source access for otherwise procedural questions.

Only alarm descriptions/possible causes and complete requirement paragraphs
are eligible. This does not construct, shorten, or authorize a procedure.
The existing extractive fallback and all earlier artifacts remain unchanged.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from local_rag.generation.evidence import (
    _source_registry, _verify_unit, resolve_citations, verified_extractive_fallback,
)
from local_rag.generation.grounding import _context_units, _policy_sources


def _fold(text):
    return " ".join("".join(c for c in unicodedata.normalize("NFKD", text.casefold())
                            if not unicodedata.combining(c)).split())


# Column roles, not corpus answers. Unknown or action-oriented columns are
# excluded rather than summarized. The preserved headers state their role.
_IDENTIFIER_COLUMNS = {"code", "codice", "alarm code", "codice allarme"}
_DESCRIPTION_COLUMNS = {"description", "descrizione", "alarm description", "descrizione allarme"}
_CAUSE_COLUMNS = {"probable cause", "probable causes", "possible cause", "possible causes",
                  "causa probabile", "cause probabili", "possibile causa", "possibili cause"}


def _column_projection(registry, unit, alarm_codes):
    if unit["block_kind"] != "table":
        return None
    rows = [s for s in unit["source_segments"] if s.get("row_index") is not None]
    if len(rows) != 1:
        return None
    source = next(b for b in registry.documents[unit["document_id"]]["blocks"]
                  if b["block_id"] == unit["block_ids"][0])
    headers = source["headers"]
    values = source["rows"][rows[0]["row_index"] - 1]
    identifiers = [i for i, header in enumerate(headers) if _fold(header) in _IDENTIFIER_COLUMNS]
    descriptions = [i for i, header in enumerate(headers) if _fold(header) in _DESCRIPTION_COLUMNS]
    if len(identifiers) != 1 or not descriptions or values[identifiers[0]].upper() not in alarm_codes:
        return None
    included = [i for i, header in enumerate(headers)
                if _fold(header) in _IDENTIFIER_COLUMNS | _DESCRIPTION_COLUMNS | _CAUSE_COLUMNS]
    excluded = [i for i in range(len(headers)) if i not in included]
    header_segment = next((s for s in unit["source_segments"] if s.get("row_index") is None), None)
    if header_segment is None:
        raise ValueError("Alarm row lacks an independently preserved source header")
    spans = []
    for cells, segment, role in ((headers, header_segment, "header"), (values, rows[0], "cell")):
        if segment["source_text"] != " | ".join(cells):
            raise ValueError("Original table cells do not reconstruct their canonical source segment")
        offset = segment["char_start"]
        for index, value in enumerate(cells):
            if index in included:
                span = {"block_id": segment["block_id"], "page": segment["page"],
                        "char_start": offset, "char_end": offset + len(value), "source_text": value,
                        "row_index": segment.get("row_index"), "column_index": index,
                        "column_header": headers[index], "role": role,
                        "bbox": copy.deepcopy(segment["bbox"]), "bbox_scope": "original table or row, not inferred cell geometry"}
                if source["text"][span["char_start"]:span["char_end"]] != value:
                    raise ValueError("Displayed alarm cell does not match original source offsets")
                spans.append(span)
            offset += len(value) + 3  # the original " | " separator
    text = " | ".join(headers[i] for i in included) + "\n" + " | ".join(values[i] for i in included)
    identity = json.dumps([unit["evidence_id"], included, spans], sort_keys=True, ensure_ascii=False)
    return {"text": text, "excerpt_kind": "descriptive_table_columns",
            "projection_id": "projection_" + hashlib.sha256(identity.encode()).hexdigest()[:20],
            "displayed_source_segments": spans,
            "projection": {"column_index_base": 0, "row_index_base": 1,
                           "source_row_index": rows[0]["row_index"],
                           "included_columns": [{"column_index": i, "header": headers[i]} for i in included],
                           "excluded_columns": [{"column_index": i, "header": headers[i]} for i in excluded],
                           "action_columns_displayed": False,
                           "text_is_complete_original_selected_cells": True,
                           "canonical_row_is_preserved_in_citation": True}}


def _full_paragraph(unit, role):
    return {"text": unit["text"], "excerpt_kind": "complete_requirement_paragraph", "fact_role": role,
            "displayed_source_segments": copy.deepcopy(unit["source_segments"]),
            "all_paragraph_conditions_preserved": True}


def bounded_factual_fallback(root: Path, snapshot, packet: dict, expansion: dict, reason: str) -> dict:
    """Expose bounded original facts without promoting a procedure to safe.

    Conflict, missing references and incomplete graph expansion still block.
    Nonprocedural requests retain the old extractive behavior. Eligibility is
    based on generic intent, source headers and source-supported qualifications,
    never question IDs, an answer lookup, or evaluation annotations.
    """
    registry = _source_registry(root, snapshot, expansion)
    _source_registry(root, snapshot, packet)
    if packet.get("question") != expansion.get("question"):
        raise ValueError("Factual fallback question differs from its source expansion")
    canonical = [_verify_unit(registry, unit) for unit in expansion["evidence"]]
    if len({u["evidence_id"] for u in canonical}) != len(canonical):
        raise ValueError("Duplicate canonical source identities")
    context = [_verify_unit(registry, unit) for unit in _context_units(expansion, canonical)]
    policy = copy.deepcopy(expansion["policy"])
    intent = copy.deepcopy(expansion.get("intent", {}))
    policy_citations = _policy_sources(expansion, canonical)
    policy_ids = {identifier for c in policy_citations for identifier in c["evidence_ids"]}
    effective = {**copy.deepcopy(packet), "policy": policy, "intent": intent,
                 "conflicts": copy.deepcopy(expansion.get("conflicts", [])),
                 "missing": copy.deepcopy(expansion.get("missing", [])),
                 "policy_citations": policy_citations,
                 "policy_evidence": [u for u in canonical if u["evidence_id"] in policy_ids],
                 "graph_summary": {"coverage": copy.deepcopy(expansion.get("coverage", {})),
                                   "limits": copy.deepcopy(expansion.get("limits", {})),
                                   "roots": copy.deepcopy(expansion.get("roots", [])),
                                   "external_references": copy.deepcopy(expansion.get("external_references", []))}}
    blocked = (effective["conflicts"] or effective["missing"]
               or policy.get("status") in {"conflict", "abstained"}
               or not expansion.get("coverage", {}).get("complete_structural_expansion", False)
               or expansion.get("limits", {}).get("truncated") or expansion.get("limits", {}).get("cycles"))
    if blocked or not intent.get("procedural_request"):
        # Do not relax the old policy on conflicts or missing procedures, and
        # do not change nonprocedural fallback behavior through this new route.
        if blocked:
            # A contradictory completeness flag must not defeat a separately
            # recorded traversal limit/cycle when delegating to the old gate.
            effective["graph_summary"]["coverage"]["complete_structural_expansion"] = False
        result = verified_extractive_fallback(root, snapshot, effective, reason=reason, max_cards=8)
        result["bounded_facts_decision"] = "source_policy_block" if blocked else "existing_nonprocedural_fallback"
        return result

    selected = []
    kind = intent.get("kind")
    if kind == "alarm":
        codes = set(re.findall(r"\bA-\d+\b", packet["question"].upper()))
        for unit in context:
            if unit.get("superseded_for_execution"):
                continue
            projection = _column_projection(registry, unit, codes)
            if projection:
                selected.append((unit, projection))
        # A qualification sentence inside a conditional paragraph is never
        # extracted alone. Organizational requirements remain source quotes,
        # including repeat-count, downtime and product-boundary conditions.
        qualification_ids = {identifier for escalation in policy.get("escalation", [])
                             for identifier in escalation.get("source_evidence_ids", [])}
        for unit in context:
            if unit["block_kind"] != "text" or unit.get("superseded_for_execution"):
                continue
            relevant_code = bool(codes & set(re.findall(r"\bA-\d+\b", unit["text"].upper())))
            qualification = bool(re.search(r"abilitat|qualificat|qualified|qualification|electrician", unit["text"], re.IGNORECASE))
            if relevant_code and qualification and unit["evidence_id"] in qualification_ids:
                selected.append((unit, _full_paragraph(unit, "qualification_and_all_source_conditions")))
    elif kind == "hazardous_access":
        for unit in context:
            if unit["block_kind"] != "text" or unit.get("superseded_for_execution"):
                continue
            safety_source = any(registry.units[u].get("safety") for u in unit["unit_ids"])
            heading = _fold(unit.get("heading") or "")
            if safety_source and re.search(r"\b(?:principi|principles)\b", heading):
                selected.append((unit, _full_paragraph(unit, "safety_principles_and_warnings")))
            elif safety_source and re.search(r"permessi? di lavoro|work permits?", heading):
                selected.append((unit, _full_paragraph(unit, "permit_requirements_and_all_exceptions")))

    if not selected:
        result = verified_extractive_fallback(root, snapshot, effective, reason=reason, max_cards=8)
        result["bounded_facts_decision"] = "no_eligible_descriptive_source_units"
        return result
    # Whole paragraphs and whole descriptive cells are the only budget unit.
    # The full graph remains available separately; no execution sequence is
    # assembled, and no evidence is silently represented as complete.
    selected = list({unit["evidence_id"]: (unit, display) for unit, display in selected}.values())
    omitted_facts = [u["evidence_id"] for u, _ in selected[8:]]
    selected = selected[:8]
    existing_ids = {card["evidence_id"]: identifier for identifier, card in packet["card_map"].items()}
    fact_cards, displays = [], []
    used = set(packet["card_map"])
    for unit, display in selected:
        identifier = existing_ids.get(unit["evidence_id"])
        if identifier is None:
            index = 1
            while f"B{index}" in used:
                index += 1
            identifier = f"B{index}"
        used.add(identifier)
        fact_cards.append({**copy.deepcopy(unit), "card_id": identifier})
        displays.append(display)
    validation_packet = {**effective, "cards": fact_cards, "card_map": {c["card_id"]: c for c in fact_cards}}
    citations = resolve_citations(root, snapshot, validation_packet, [c["card_id"] for c in fact_cards])
    excerpts = []
    for card, display, citation in zip(fact_cards, displays, citations):
        citation = {**citation, "displayed_source_segments": copy.deepcopy(display["displayed_source_segments"])}
        if display.get("projection"):
            citation["projection"] = copy.deepcopy(display["projection"])
            citation["projection_id"] = display["projection_id"]
        excerpts.append({"card_id": card["card_id"], "evidence_id": card["evidence_id"],
                         "language": card.get("language"), "citation": citation, **copy.deepcopy(display)})
    label = ("Fatti documentali circoscritti, riportati come citazioni nelle lingue originali. "
             "Non costituiscono una procedura operativa completa, una diagnosi confermata o un'autorizzazione all'intervento.")
    pieces = [label]
    for excerpt in excerpts:
        projection = excerpt.get("projection")
        note = ""
        if projection:
            note = " Colonne escluse: " + ", ".join(c["header"] for c in projection["excluded_columns"]) + "."
        pieces.append(f"[{excerpt['card_id']}] Citazione documentale originale.{note}\n{excerpt['text']}")
    selected_ids = {c["evidence_id"] for c in fact_cards}
    limitations = [*policy.get("limitations", []),
                  "Sono mostrati soltanto fatti descrittivi e requisiti documentali: nessun passo numerato o sequenza operativa.",
                  "Dipendenze, qualifiche, permessi, verifiche e vincoli completi restano necessari; questi estratti non ne certificano l'esecuzione."]
    if kind == "alarm":
        limitations.append("Le cause indicate dalla fonte sono possibili cause, non una diagnosi; la colonna operativa della tabella non è mostrata.")
    if omitted_facts:
        limitations.append("Ulteriori unità descrittive sono escluse per il limite di otto estratti; la copertura resta parziale.")
    return {"status": "partial", "mode": "bounded_factual_fallback", "fallback": True,
            "generated": False, "complete": False, "operational": False,
            "answer_it": "\n\n".join(pieces), "reason": reason, "excerpts": excerpts,
            "citations": [e["citation"] for e in excerpts], "policy_citations": policy_citations,
            "limitations": limitations, "escalation": copy.deepcopy(policy.get("escalation", [])),
            "bounded_facts_decision": "verified_descriptive_sources_only", "source_policy": policy,
            "dependency_summary": copy.deepcopy(effective["graph_summary"]),
            "omitted_bounded_fact_evidence_ids": omitted_facts,
            "omitted_evidence_ids": [u["evidence_id"] for u in context if u["evidence_id"] not in selected_ids],
            "omitted_card_ids": [i for i, c in packet["card_map"].items() if c["evidence_id"] not in selected_ids]}
