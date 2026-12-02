"""Deterministic Italian CLI formatting of an already validated answer.

This module does not infer citations or validate semantic support. It renders
the canonical source metadata supplied by the pipeline, never model-written
page descriptions or citation strings.
"""
from __future__ import annotations

import json


def _text(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _citation(citation):
    identifier = citation.get("citation_id") or citation.get("card_id")
    label = f"[{identifier}]" if identifier else "[ID citazione non disponibile]"
    filename = citation.get("filename") or "file non disponibile"
    revision = citation.get("revision")
    pages = citation.get("pages")
    if citation.get("document_format") == "docx" and citation.get("locations"):
        labels = []
        for item in citation["locations"]:
            text = ("paragrafo " + str(item["paragraph"]) if item.get("kind") == "paragraph"
                    else "tabella " + str(item.get("table", "—")))
            if item.get("row") is not None:
                text += ", riga " + str(item["row"])
            if item.get("section"):
                text += " · sezione " + str(item["section"])
            if text not in labels:
                labels.append(text)
        location = "; ".join(labels) + " (DOCX: pagine non determinate)"
    elif isinstance(pages, list) and pages and all(type(page) is int and page > 0 for page in pages):
        location = "pagine fisiche " + ", ".join(str(page) for page in sorted(set(pages)))
    else:
        location = "pagine fisiche non disponibili"
    evidence_ids = citation.get("evidence_ids")
    if evidence_ids is None:
        evidence_ids = [citation["evidence_id"]] if citation.get("evidence_id") else []
    if not isinstance(evidence_ids, list) or any(not isinstance(value, str) for value in evidence_ids):
        raise ValueError("Canonical evidence identifiers must be a list of strings")
    parts = [f"{label} {filename}", f"revisione {revision}" if revision is not None else "revisione non disponibile",
             location, "evidenze " + ", ".join(evidence_ids) if evidence_ids else "ID evidenza non disponibile"]
    if citation.get("version_id"):
        parts.append("versione " + citation["version_id"])
    if citation.get("purpose"):
        parts.append("ambito " + citation["purpose"])
    return " — ".join(parts)


def render_answer(answer: dict) -> str:
    """Format source citations separately from reviewed policy citations."""
    if not isinstance(answer, dict) or not isinstance(answer.get("answer_it"), str):
        raise ValueError("Rendering requires an answer object with answer_it text")
    lines = [f"Stato: {answer.get('status', 'non disponibile')}",
             f"Modalità: {answer.get('mode', 'non disponibile')}", "", answer["answer_it"]]
    for key, label in (("citations", "Citazioni dei contenuti"),
                       ("policy_citations", "Citazioni delle regole e delle escalation")):
        citations = answer.get(key) or []
        if not isinstance(citations, list) or any(not isinstance(citation, dict) for citation in citations):
            raise ValueError("Canonical citations must be a list of source objects")
        lines.extend(["", label + ":"])
        lines.extend("- " + _citation(citation) for citation in citations)
        if not citations:
            lines.append("- Nessuna.")
    limitations = answer.get("limitations") or []
    if limitations:
        lines.extend(["", "Limiti:"])
        lines.extend("- " + _text(item) for item in limitations)
    escalation = answer.get("escalation") or []
    if escalation:
        lines.extend(["", "Escalation:"])
        for item in escalation:
            if not isinstance(item, dict):
                lines.append("- " + _text(item))
                continue
            parts = [str(item.get("role") or "Destinatario non disponibile")]
            if item.get("reason"):
                parts.append(str(item["reason"]))
            for field, label in (("source_evidence_ids", "evidenze"), ("policy_citation_ids", "citazioni delle regole")):
                if item.get(field):
                    parts.append(label + " " + ", ".join(item[field]))
            lines.append("- " + " — ".join(parts))
    return "\n".join(lines) + "\n"
