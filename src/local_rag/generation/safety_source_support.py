"""Conservative scope restriction, not a general contradiction/entailment judge.

The local generator can preserve the word 'non' while reversing the relation
it modifies, and can invent an ordering between two valid source facts.
Until independent semantic support is available, hazardous-access and source
isolation-negation contexts use the existing verified-excerpt path only.
Correct paraphrases are withheld too; this is not a claim they are false.
"""
from __future__ import annotations

import re


SOURCE_SUPPORT_REASON = (
    "Safety-critical paraphrases require independent factual support; use verified source excerpts"
)
_NEGATION = re.compile(r"\b(?:non|not|never|no|vietat\w*|proibit\w*)\b", re.I)
_ISOLATION = re.compile(r"\b(?:isolament\w*|isolar\w*|isolat\w*)\b", re.I)


def source_support_requirement(packet) -> dict:
    """Use retained context, never candidate-selected citation IDs or negations.

    Adding a disclaimer, dropping a source ID, or moving an instruction into
    passive/nominal wording cannot authorize a generated safety paraphrase.
    A not-applicable result supplies no factual-support verdict.
    """
    if not isinstance(packet, dict):
        raise ValueError("Source-support context is unavailable")
    intent = packet.get("intent") or {}
    if not isinstance(intent, dict):
        raise ValueError("Source-support intent is invalid")
    if intent.get("kind") == "hazardous_access":
        return {"requires_excerpts": True, "scope": "hazardous_access", "reason": SOURCE_SUPPORT_REASON}
    # Inspect all retained cards and reviewed policy evidence, including units
    # the model did not cite. Never remove or modify the underlying source text.
    for field in ("cards", "policy_evidence"):
        units = packet.get(field) or []
        if not isinstance(units, list):
            raise ValueError("Source-support evidence is invalid")
        for unit in units:
            if not isinstance(unit, dict) or not isinstance(unit.get("text"), str):
                continue
            # PDF line wrapping is whitespace, not the end of a proposition.
            for sentence in re.split(r"[.!?]+", " ".join(unit["text"].split())):
                if _NEGATION.search(sentence) and _ISOLATION.search(sentence):
                    return {"requires_excerpts": True, "scope": "isolation_negation",
                            "reason": SOURCE_SUPPORT_REASON}
    return {"requires_excerpts": False, "scope": "not_applicable",
            "reason": "Outside this bounded support restriction; factual support is not established"}
