"""Conservative source-derived PPE coverage, separate from factual support.

Only whole source spans are recognized. A different paraphrase can be correct
but remains unverified here; this module never certifies a complete answer.
"""
from __future__ import annotations

import json
import re


COVERAGE_REASON = "Required PPE evidence coverage is missing or unverified"
_PPE = re.compile(r"\b(?:dpi|ppe|(?:personal\s+)?protective\s+equipment|dispositivi\s+di\s+protezione)\b", re.I)
_MANDATORY = re.compile(r"\b(?:obbligator\w*|richiest\w*|necessar\w*|mandatory|required|must|shall)\b", re.I)
_LOGISTICS = re.compile(r"\b(?:ritir\w*|consegn\w*|acquist\w*|prelev\w*|collect\w*|purchas\w*)\b", re.I)
_ADDITIONAL = re.compile(r"\b(?:aggiuntiv\w*|additional|extra)\b", re.I)
_LABELS = re.compile(r"\b(?:dpi di base|dpi generali|dpi aggiuntivi|in aggiunta|per)\b", re.I)
_PUNCTUATION = re.compile(r"[\s.,;:!?()\[\]{}\"'«»“”‘’|/\\\-–—*]+")
_MAX_CARDS, _MAX_UNITS, _MAX_SPANS = 32, 16, 8
_MAX_CARD_TEXT, _MAX_TOTAL_TEXT, _MAX_CANDIDATE = 12000, 16000, 8000


def _normal(text):
    # Some structured responses double-escape layout whitespace inside the
    # JSON string. Normalize those three whitespace escapes only, never decode
    # arbitrary escapes or remove words/conditions. Keep the raw draft intact.
    return " ".join(re.sub(r"\\[nrt]", " ", text).casefold().split())


def _empty(applicable):
    return {"applicable": applicable, "ready": not applicable, "required_card_ids": [],
            "units": [], "missing_evidence_ids": [],
            "reason": COVERAGE_REASON if applicable else "PPE coverage does not apply; no completeness verdict"}


def _baseline_spans(text):
    # Preserve scope, conditions, all list entries and alternatives in the
    # complete mandatory sentence. Logistics are not PPE requirements.
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text)
            if ":" in sentence and _MANDATORY.search(sentence) and not _LOGISTICS.search(sentence)]


def _row_spans(card):
    lines = [line.strip() for line in card["text"].splitlines() if line.strip()]
    if not lines or "|" not in lines[0]:
        return None
    headers = [cell.strip() for cell in lines[0].split("|")]
    columns = [index for index, header in enumerate(headers) if _PPE.search(header)]
    if not columns:
        return None
    # An ambiguous full table or wrapped/misaligned row is not silently
    # converted into a made-up checklist.
    if len(columns) != 1 or len(lines) != 2:
        raise ValueError("Unrecognized PPE row shape")
    cells = [cell.strip() for cell in lines[1].split("|")]
    if len(cells) != len(headers) or len(cells) < 2 or not all(cells):
        raise ValueError("Incomplete PPE row")
    ppe_column = columns[0]
    spans = [cell for index, cell in enumerate(cells) if index != ppe_column] + [cells[ppe_column]]
    return spans, bool(_ADDITIONAL.search(headers[ppe_column]))


def build_coverage_plan(packet) -> dict:
    """Record required source units before card/token budget reduction."""
    packet = packet if isinstance(packet, dict) else {}
    intent = packet.get("intent") if isinstance(packet.get("intent"), dict) else {}
    question = packet.get("question", "")
    applicable = intent.get("kind") == "protective_equipment" or bool(
        isinstance(question, str) and _PPE.search(question))
    plan = _empty(applicable)
    if not applicable:
        return plan
    cards, selection = packet.get("cards"), packet.get("selection") or {}
    if not isinstance(cards, list) or len(cards) > _MAX_CARDS or not isinstance(selection, dict):
        return plan
    required = selection.get("required_companion_evidence_ids", [])
    omitted = selection.get("omitted_required_companion_ids", [])
    if any(not isinstance(values, list) or any(not isinstance(v, str) or not v for v in values)
           for values in (required, omitted)):
        return plan
    required = list(dict.fromkeys(required + omitted))
    by_evidence, card_ids = {}, set()
    for card in cards:
        if not isinstance(card, dict):
            return plan
        eid, cid, text = card.get("evidence_id"), card.get("card_id"), card.get("text")
        if (not isinstance(eid, str) or not eid or not isinstance(cid, str) or not cid
                or not isinstance(text, str) or len(text) > _MAX_CARD_TEXT
                or eid in by_evidence or cid in card_ids):
            return plan
        by_evidence[eid] = card
        card_ids.add(cid)
        if isinstance(card.get("selection"), dict) and card["selection"].get("required_companion") is True:
            if eid not in required:
                required.append(eid)
    plan["missing_evidence_ids"] = [eid for eid in required if eid not in by_evidence]
    units, invalid, needs_baseline = [], bool(omitted or plan["missing_evidence_ids"]), False
    for eid in required:
        card = by_evidence.get(eid)
        if card is None:
            continue
        spans = _baseline_spans(card["text"])
        if not spans:
            invalid = True
        else:
            units.append({"card_id": card["card_id"], "evidence_id": eid, "role": "baseline", "spans": spans})
    for card in cards:
        if card["evidence_id"] in required:
            continue
        try:
            found = _row_spans(card)
        except ValueError:
            invalid = True
            continue
        if found is not None:
            spans, additional = found
            needs_baseline = needs_baseline or additional
            units.append({"card_id": card["card_id"], "evidence_id": card["evidence_id"],
                          "role": "additional", "spans": spans})
    plan["units"] = units
    plan["required_card_ids"] = list(dict.fromkeys(unit["card_id"] for unit in units))
    oversized = (len(units) > _MAX_UNITS or any(len(u["spans"]) > _MAX_SPANS for u in units)
                 or sum(len(s) for u in units for s in u["spans"]) > _MAX_TOTAL_TEXT)
    has_baseline = any(unit["role"] == "baseline" for unit in units)
    plan["ready"] = bool(units) and not invalid and not oversized and (has_baseline or not needs_baseline)
    if plan["ready"]:
        plan["reason"] = "Required PPE source spans are available; coverage is not factual support"
    return plan


def coverage_decision(plan, candidate) -> dict:
    """Require both source IDs and intact source spans, without semantic claims."""
    result = {"passed": False, "reason": COVERAGE_REASON, "missing_card_ids": [],
              "missing_span_card_ids": [], "complete_answer_certified": False}
    if not isinstance(plan, dict):
        return result
    if plan.get("applicable") is False:
        return {**result, "passed": True, "reason": "PPE coverage does not apply; no completeness verdict"}
    candidate = candidate if isinstance(candidate, dict) else {}
    text, ids = candidate.get("answer_it"), candidate.get("evidence_ids")
    if not isinstance(text, str) or len(text) > _MAX_CANDIDATE:
        text = ""
    valid_ids = isinstance(ids, list) and all(isinstance(i, str) for i in ids) and len(set(ids)) == len(ids)
    ids = ids if valid_ids else []
    normalized = _normal(text)
    required = plan.get("required_card_ids", [])
    units = plan.get("units", [])
    result["missing_card_ids"] = [cid for cid in required if cid not in ids]
    result["missing_span_card_ids"] = list(dict.fromkeys(
        unit["card_id"] for unit in units if any(_normal(span) not in normalized for span in unit["spans"])))
    if (plan.get("ready") is not True or not valid_ids or not text.strip()
            or result["missing_card_ids"] or result["missing_span_card_ids"]):
        return result
    # Presence alone is insufficient: a negation, substitution or invented
    # framing around the preserved words must not masquerade as coverage.
    remaining = normalized
    spans = {_normal(span) for unit in units for span in unit["spans"]}
    for span in sorted(spans, key=len, reverse=True):
        remaining = remaining.replace(span, " ")
    remaining = _LABELS.sub(" ", remaining)
    remaining = _PUNCTUATION.sub(" ", remaining).strip()
    if remaining:
        return result
    result.update(passed=True, reason="Required source spans and citations are present; factual support and completeness are not certified")
    return result


def coverage_prompt(plan) -> str:
    """Short instruction plus bounded literal source spans, never invented items."""
    if not isinstance(plan, dict) or plan.get("applicable") is not True:
        return ""
    if plan.get("ready") is not True:
        return "Le evidenze DPI obbligatorie sono incomplete o non verificabili: non inventare un elenco completo."
    lines = ["DPI: riporta due gruppi, prima DPI di base e poi DPI aggiuntivi. Copia integralmente i testi fonte seguenti, condizioni e alternative comprese; usa tutti gli ID richiesti. Non aggiungere logistica, dosaggi o metodi."]
    for unit in plan["units"]:
        label = "DPI di base" if unit["role"] == "baseline" else "DPI aggiuntivi"
        lines.append(f"[{unit['card_id']}] {label}: " + " ; ".join(json.dumps(span, ensure_ascii=False) for span in unit["spans"]))
    lines.append("In answer_it copia OGNI testo tra virgolette PER INTERO, incluso l'inizio della frase, "
                 "il testo prima dei due punti e l'attività con le parentesi. Non limitarti ai nomi dei DPI. "
                 "Mantieni soltanto le etichette DPI di base e DPI aggiuntivi e questi testi completi; "
                 "gli ID vanno nel campo evidence_ids.")
    return "\n".join(lines)
