"""Small factual evidence cards, pinned citations, and labeled source excerpts.

This module never decides that a maintenance procedure is executable. The full
dependency graph and its policy remain separate from query-focused cards.
Selection uses source text, reviewed terminology, and retrieval ranks; it does
not read evaluation questions, annotations, or reference answers.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import re
import unicodedata

from local_rag.generation.grounding import _context_units, _policy_sources
from local_rag.references import StructuralRegistry
from local_rag.retrieval.hybrid import expand_question, load_config


_STOP = set("a al alla alle allo agli ai anche che chi come con da dal dalla dalle dei del della delle dello di e ed gli i il in la le lo ma nel nella nelle non o per prima dopo quale quali quanto quanti ogni quando cosa devo deve fare serve servono sono un una uno se va piu due personal personale the a an and are as at be by for from how in is of on or should that the to what when which with would please linea machine macchina manutenzione maintenance".split())


def _terms(text: str) -> set[str]:
    normalized = "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))
    words = re.findall(r"[^\W_]+(?:[-.][^\W_]+)*", normalized)
    # Conservative final-vowel folding handles Italian plurals without merging
    # unrelated prefixes such as intervallo/intervento. Reviewed query variants
    # provide bilingual and verb-form alternatives; no answer terms are added.
    return {word[:-1] if len(word) > 4 and word[-1] in "aeio" and not any(c.isdigit() for c in word) else word
            for word in words if word not in _STOP and len(word) > 1 and not word.isdigit()}


def _unique(values):
    return list(dict.fromkeys(values))


def _source_registry(root, snapshot, packet):
    if packet.get("generation_id") != snapshot.generation_id or packet.get("versions") != snapshot.generation["versions"]:
        raise ValueError("Evidence packet does not match the pinned source snapshot")
    return StructuralRegistry(Path(root), snapshot)


def _verify_unit(registry: StructuralRegistry, unit: dict) -> dict:
    """Reconstruct identity/text/spans from the immutable extraction itself."""
    alias = unit.get("document_id")
    if alias not in registry.documents or len(unit.get("block_ids", [])) != 1:
        raise ValueError("Evidence must identify one known canonical source block")
    source = next((b for b in registry.documents[alias]["blocks"] if b["block_id"] == unit["block_ids"][0]), None)
    if source is None:
        raise ValueError("Evidence source block does not exist in the pinned extraction")
    units = unit.get("unit_ids", [])
    if not units or any(u not in registry.units or registry.units[u].get("document_id") != alias for u in units):
        raise ValueError("Evidence structural membership does not match its document")
    rows = {s["row_index"] for s in unit.get("source_segments", []) if s.get("row_index") is not None}
    if rows:
        if len(rows) != 1 or source["kind"] != "table":
            raise ValueError("A row card must identify exactly one original table row")
        row_number = next(iter(rows))
        if type(row_number) is not int or not 1 <= row_number <= len(source["rows"]):
            raise ValueError("Invalid original source row number")
        source = {**source, "selected_row_index": row_number - 1, "selected_row": source["rows"][row_number - 1]}
    for identifier in units:
        members = registry.resolve_unit(identifier)
        if not any(b["block_id"] == source["block_id"]
                   and ("selected_row_index" not in b or b["selected_row_index"] == source.get("selected_row_index")) for b in members):
            raise ValueError("Evidence structural membership does not contain its source block/row")
    expected = registry.evidence_for_block(units[0], source)
    for field in ("evidence_id", "generation_id", "document_id", "version_id", "sha256", "revision", "filename",
                  "title", "pages", "source_path", "text", "block_ids", "block_kind", "section", "procedure_id",
                  "step_numbers", "table_ids", "source_segments", "source_chunk_ids", "language", "authority", "scope", "heading", "mandatory"):
        if json.dumps(unit.get(field), sort_keys=True) != json.dumps(expected.get(field), sort_keys=True):
            raise ValueError(f"Evidence {field} differs from the immutable source")
    for field in ("document_format", "locations", "authority_review_status"):
        if unit.get(field) != expected.get(field):
            raise ValueError(f"Evidence {field} differs from the immutable source")
    if unit.get("parent_table_evidence_id"):
        if unit.get("row_index") != next(iter(rows), None) or unit.get("parent_table_row_count") != len(source["rows"]):
            raise ValueError("Row-view identity or complete table size differs from source")
        if unit.get("table_headers") != source["headers"] or unit.get("table_caption") != source.get("heading"):
            raise ValueError("Row header or caption differs from its source table")
    return copy.deepcopy(unit)


def _ranked_chunk_positions(snapshot, ranked_chunks):
    positions = {}
    for position, candidate in enumerate(ranked_chunks, 1):
        identifier = candidate.get("chunk_id")
        canonical = snapshot.by_id.get(identifier)
        if canonical is None or candidate.get("version_id") != canonical["version_id"] or candidate.get("generation_id", snapshot.generation_id) != snapshot.generation_id:
            raise ValueError("Ranked card-selection evidence belongs to another snapshot")
        positions.setdefault(identifier, position)
    return positions


def _row_body(unit):
    rows = [s["source_text"] for s in unit["source_segments"] if s.get("row_index") is not None]
    return "\n".join(rows) if rows else unit["text"]


def _row_subject(unit):
    if unit["block_kind"] != "table":
        return ""
    row = _row_body(unit).split(" | ")
    headers = unit.get("table_headers") or unit["text"].split("\n", 1)[0].split(" | ")
    index = next((i for i, header in enumerate(headers) if re.fullmatch(r"component(?:e)?", header.strip(), re.IGNORECASE)), 0)
    subject = row[index] if index < len(row) else row[0]
    # Parenthesized descriptions do not make the base component less specific
    # than a different component carrying an additional unrequested qualifier.
    return re.sub(r"\([^)]*\)", "", subject)


def _table_references(unit):
    # Parsed hints become a selection link only when the referenced table is
    # independently present in the verified candidates. They never add facts.
    return {(ref.get("target_document_hint") or unit["document_id"], ref.get("target_id"))
            for ref in unit.get("references", []) if ref.get("kind") == "table"}


def build_evidence_cards(root: Path, snapshot, question: str, expansion: dict,
                         ranked_chunks: list[dict], *, max_cards=8) -> dict:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Evidence selection requires a nonempty question")
    if type(max_cards) is not int or not 1 <= max_cards <= 32:
        raise ValueError("max_cards must be an integer from 1 to 32")
    registry = _source_registry(root, snapshot, expansion)
    canonical = [_verify_unit(registry, unit) for unit in expansion["evidence"]]
    if len({u["evidence_id"] for u in canonical}) != len(canonical):
        raise ValueError("Canonical evidence IDs must be unique")
    candidates = [_verify_unit(registry, unit) for unit in _context_units(expansion, canonical)]
    positions = _ranked_chunk_positions(snapshot, ranked_chunks)
    query_expansion = expand_question(question, load_config(Path(root)))
    original_terms = _terms(question)
    query_terms = set().union(*(_terms(v["question"]) for v in query_expansion["variants"]))
    content = [u for u in candidates if u["block_kind"] != "heading"]
    bodies = {u["evidence_id"]: _terms(_row_body(u)) for u in content}
    frequency = {term: sum(term in words for words in bodies.values()) for term in query_terms}
    scored = []
    for unit in content:
        matched = query_terms & bodies[unit["evidence_id"]]
        if not matched:
            continue
        # Table headers/captions cannot make every activity row relevant. A
        # row must match in its actual cells, including its subject label.
        subject_terms = {t for t in _terms(_row_subject(unit)) if not any(c.isdigit() for c in t) or t in query_terms}
        subject_matches = query_terms & subject_terms
        topical = sum((1.5 if term in original_terms else 1.0) * (1 + math.log((len(content)+1)/(frequency[term]+1))) for term in matched)
        topical += 2.0 * len(subject_matches)
        source_rank = min((positions[i] for i in unit["source_chunk_ids"] if i in positions), default=None)
        root = bool(set(unit["unit_ids"]) & set(expansion.get("roots", [])))
        if not root and source_rank is None and not subject_matches:
            # A loosely matching mandatory-policy paragraph stays in policy,
            # rather than displacing direct factual root/row evidence.
            continue
        score = topical + (1.5 if root else 0) + (2.0 / (source_rank + 1) if source_rank else 0)
        scored.append({"unit": unit, "score": score, "matched_terms": sorted(matched),
                       "subject_matches": sorted(subject_matches), "source_rank": source_rank,
                       "subject_match_fraction": len(subject_matches) / len(subject_terms) if subject_terms else 0.0,
                       "root": root, "required_companion": False})
    # When a table has an explicitly matching activity/component label, do not
    # select other rows just because their value cells repeat a generic word
    # such as "DPI". Preserve every equally specific matching subject.
    best_subject = {}
    for item in scored:
        if item["unit"]["block_kind"] == "table" and item["subject_matches"]:
            key = (item["unit"]["document_id"], tuple(item["unit"]["table_ids"]))
            best_subject[key] = max(best_subject.get(key, 0), item["subject_match_fraction"])
    scored = [item for item in scored if item["unit"]["block_kind"] != "table"
              or (item["unit"]["document_id"], tuple(item["unit"]["table_ids"])) not in best_subject
              or item["subject_match_fraction"] >= best_subject[(item["unit"]["document_id"], tuple(item["unit"]["table_ids"]))]]
    scored.sort(key=lambda x: (-x["score"], x["source_rank"] or 10**9, x["unit"]["evidence_id"]))
    # General requirements attached to an activity table must accompany a
    # matching activity row. Keep the complete paragraph and all conditions.
    table_keys = {(r["unit"]["document_id"], t) for r in scored if r["unit"]["block_kind"] == "table"
                  for t in r["unit"]["table_ids"]}
    by_id = {r["unit"]["evidence_id"]: r for r in scored}
    companions = []
    for unit in content:
        if unit["block_kind"] != "text" or not (_table_references(unit) & table_keys):
            continue
        if not re.search(r"\b(?:sempre|in aggiunta|all|always|in addition)\b", unit["text"], re.IGNORECASE):
            continue
        item = by_id.get(unit["evidence_id"], {"unit": unit, "score": 0.0, "matched_terms": [],
                       "subject_matches": [], "source_rank": None, "root": bool(set(unit["unit_ids"]) & set(expansion.get("roots", [])))})
        item["required_companion"] = True
        companions.append(item)
    # Keep the strongest direct evidence first, then its general-requirement
    # companions. This also keeps a tiny fallback from quoting only the base
    # requirements while omitting the activity-specific row.
    ordered = scored[:1] + companions + scored[1:]
    seen, ordered_unique = set(), []
    for item in ordered:
        identifier = item["unit"]["evidence_id"]
        if identifier not in seen:
            ordered_unique.append(item)
            seen.add(identifier)
    chosen = ordered_unique[:max_cards]
    cards = [{**copy.deepcopy(item["unit"]), "card_id": f"C{index}",
              "selection": {key: value for key, value in item.items() if key != "unit"}}
             for index, item in enumerate(chosen, 1)]
    selected = {c["evidence_id"] for c in cards}
    policy_citations = _policy_sources(expansion, canonical)
    policy_ids = {identifier for citation in policy_citations for identifier in citation["evidence_ids"]}
    return {"generation_id": snapshot.generation_id, "versions": copy.deepcopy(expansion["versions"]),
            "question": question, "cards": cards, "card_map": {c["card_id"]: c for c in cards},
            "policy": copy.deepcopy(expansion["policy"]), "intent": copy.deepcopy(expansion.get("intent", {})),
            "conflicts": copy.deepcopy(expansion.get("conflicts", [])), "missing": copy.deepcopy(expansion.get("missing", [])),
            "policy_citations": policy_citations, "policy_evidence": [u for u in canonical if u["evidence_id"] in policy_ids],
            "graph_summary": {"coverage": copy.deepcopy(expansion.get("coverage", {})),
                              "limits": copy.deepcopy(expansion.get("limits", {})), "roots": expansion.get("roots", []),
                              "external_references": copy.deepcopy(expansion.get("external_references", []))},
            "selection": {"method": "query/source-row lexical overlap, root provenance and ranked source chunks; general requirement companions",
                          "max_cards": max_cards, "eligible_factual_units": len(ordered_unique),
                          "omitted_relevant_evidence_ids": [x["unit"]["evidence_id"] for x in ordered_unique[max_cards:]],
                          "excluded_by_relevance_ids": [u["evidence_id"] for u in content if u["evidence_id"] not in seen],
                          "factual_context_incomplete": len(ordered_unique) > max_cards,
                          "required_companion_evidence_ids": [x["unit"]["evidence_id"] for x in companions],
                          "omitted_required_companion_ids": [x["unit"]["evidence_id"] for x in companions if x["unit"]["evidence_id"] not in selected],
                          "complete_answer_certified": False, "query_expansion": query_expansion},
            "omitted_evidence_ids": [u["evidence_id"] for u in content if u["evidence_id"] not in selected],
            "metadata_exclusions": [u["evidence_id"] for u in candidates if u["block_kind"] == "heading"]}


def _citation(unit, card_id=None):
    fields = ("evidence_id", "document_id", "version_id", "sha256", "revision", "title", "filename", "pages",
              "section", "procedure_id", "table_ids", "source_path", "source_chunk_ids", "source_segments")
    result = {key: copy.deepcopy(unit.get(key)) for key in fields}
    result["source_block_ids"] = list(unit["block_ids"])
    if card_id:
        result["card_id"] = card_id
        result["citation_id"] = card_id
    for key in ("row_index", "parent_table_evidence_id", "table_caption", "document_format", "locations", "authority_review_status"):
        if key in unit:
            result[key] = copy.deepcopy(unit[key])
    return result


def resolve_citations(root: Path, snapshot, packet: dict, card_ids: list[str]) -> list[dict]:
    """Resolve model-provided card IDs only; never accept its page/version text."""
    if not isinstance(card_ids, list) or any(not isinstance(i, str) for i in card_ids):
        raise ValueError("Citation IDs must be a list of card identifiers")
    registry = _source_registry(root, snapshot, packet)
    result = []
    for identifier in _unique(card_ids):
        unit = packet["card_map"].get(identifier)
        if unit is None or unit.get("card_id") != identifier:
            raise ValueError("Citation ID is not an available evidence card")
        result.append(_citation(_verify_unit(registry, unit), identifier))
    return result


def verified_extractive_fallback(root: Path, snapshot, packet: dict, *, reason: str, max_cards=3) -> dict:
    """Return labeled ORIGINAL source units, never a generated paraphrase."""
    if type(max_cards) is not int or not 1 <= max_cards <= 8:
        raise ValueError("Fallback max_cards must be an integer from 1 to 8")
    registry = _source_registry(root, snapshot, packet)
    policy_units = [_verify_unit(registry, unit) for unit in packet.get("policy_evidence", [])]
    policy_citations = _policy_sources(packet, policy_units)
    policy = packet["policy"]
    unsafe_scope = (packet.get("conflicts") or packet.get("missing") or packet.get("intent", {}).get("procedural_request")
                    or policy.get("status") in {"conflict", "abstained"}
                    or not packet.get("graph_summary", {}).get("coverage", {}).get("complete_structural_expansion", False))
    available = [] if unsafe_scope else [_verify_unit(registry, packet["card_map"][c["card_id"]])
                                        for c in packet["cards"] if c["card_id"] in packet["card_map"]]
    eligible = [c for c in available if c["block_kind"] != "procedure_step" and not c.get("superseded_for_execution")]
    chosen = eligible[:max_cards]
    citations = resolve_citations(root, snapshot, packet, [c["card_id"] for c in chosen])
    excerpts = [{"card_id": c["card_id"], "evidence_id": c["evidence_id"], "text": c["text"],
                 "language": c.get("language"), "citation": citation}
                for c, citation in zip(chosen, citations)]
    status = "conflict" if packet.get("conflicts") or policy.get("status") == "conflict" else "partial" if excerpts else "abstained"
    label = "Fallback estrattivo verificato: citazioni testuali nelle lingue originali, non una risposta generata né una procedura operativa completa."
    answer = label + ("\n\n" + "\n\n".join(f"[{e['card_id']}] {e['text']}" for e in excerpts) if excerpts else " Nessun estratto operativo viene proposto per questa richiesta.")
    return {"status": status, "mode": "verified_extractive_fallback", "fallback": True,
            "generated": False, "complete": False, "operational": False, "answer_it": answer,
            "excerpts": excerpts, "citations": citations, "policy_citations": policy_citations,
            "reason": reason, "limitations": [*policy.get("limitations", []),
                 "Estratti originali non parafrasati; la copertura della domanda non è certificata completa."],
            "escalation": copy.deepcopy(policy.get("escalation", [])),
            "omitted_card_ids": [c["card_id"] for c in packet["cards"] if c not in chosen],
            "omitted_evidence_ids": copy.deepcopy(packet.get("omitted_evidence_ids", []))}
