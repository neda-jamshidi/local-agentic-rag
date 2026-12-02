"""Presentation metadata for a fallback that has already passed source checks.

This projection never decides whether an answer or action is allowed. It copies
reviewed dependency diagnostics and links only policy citations already emitted
by the source-verified fallback. It must run after that fallback, not instead of it.
"""
from __future__ import annotations

from copy import deepcopy


def with_block_details(answer: dict, expansion: dict) -> dict:
    if answer.get("status") not in {"conflict", "abstained", "blocked"}:
        return answer

    conflicts = []
    for index, conflict in enumerate(expansion.get("conflicts", [])):
        reference = str(conflict.get("conflict_id", index))
        citation_ids = list(dict.fromkeys(
            citation["citation_id"] for citation in answer.get("policy_citations", [])
            if citation.get("purpose") == "conflict"
            and citation.get("policy_ref") == reference and citation.get("citation_id")
        ))
        # Do not attach an uncited explanation to a previously verified answer.
        if citation_ids:
            conflicts.append({"conflict_id": reference,
                              "description": conflict.get("description", ""),
                              "governing_source": conflict.get("governing_source", ""),
                              "citation_ids": citation_ids})

    missing = [{key: deepcopy(item.get(key))
                for key in ("unit_id", "description", "reason", "mandatory")}
               for item in expansion.get("missing", [])]
    result = deepcopy(answer)
    result["blocked_details"] = {"conflicts": conflicts, "missing_references": missing}
    return result
