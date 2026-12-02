"""Offline source-review classification, never a runtime answer-release gate.

The reviewer supplies semantic findings after reading the pinned source units.
Hashes bind those findings to one response, request and evidence packet. They
provide change detection, not reviewer authentication or semantic proof.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any


RUBRIC_ID = "phase3c-source-review-v1"
REVIEWER_KIND = "coding_assistant_source_review"
AUDIT_LIMITATION = (
    "Offline coding-assistant source review; not expert certification, an "
    "independent runtime model verdict, or authorization to display an answer."
)
ASSESSMENT_VALUES = {
    "semantic_support": {"supported", "unsupported", "mixed", "unreviewable"},
    "completeness": {"complete", "partial", "unreviewable"},
    "conditions": {"preserved", "narrowed", "changed", "unreviewable"},
    "source_citation_alignment": {"pass", "fail", "unreviewable"},
    "factual_scope": {"pass", "fail", "unreviewable"},
    "italian_readability": {"pass", "minor_issues", "fail", "unreviewable"},
}


def _json_hash(value: Any) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def review_binding(raw_response: str, request: dict, packet: dict) -> dict[str, str]:
    """Bind the unmodified response bytes and complete supplied JSON artifacts."""
    if not isinstance(raw_response, str):
        raise TypeError("raw_response must be the recorded response string")
    if not isinstance(request, dict) or not isinstance(packet, dict):
        raise TypeError("request and packet must be JSON objects")
    return {
        "response_sha256": hashlib.sha256(raw_response.encode("utf-8")).hexdigest(),
        "request_sha256": _json_hash(request),
        "packet_sha256": _json_hash(packet),
    }


def _review_errors(review: dict, packet: dict) -> list[str]:
    errors = []
    if review.get("reviewer_kind") != REVIEWER_KIND:
        errors.append("Expected a coding-assistant source review, not a model self-verdict")
    if review.get("rubric_id") != RUBRIC_ID:
        errors.append("Unknown source-review rubric")
    assessment = review.get("assessment")
    if not isinstance(assessment, dict):
        return errors + ["Missing source-review assessment"]
    for name, choices in ASSESSMENT_VALUES.items():
        if not isinstance(assessment.get(name), str) or assessment[name] not in choices:
            errors.append(f"Invalid assessment field: {name}")
    findings = review.get("findings")
    if not isinstance(findings, list) or not findings:
        return errors + ["Source review requires explicit source-linked findings"]
    known_ids = set(packet.get("card_map", {}))
    if not known_ids:
        known_ids = {card.get("card_id") for card in packet.get("cards", [])}
    verdicts = set()
    for index, finding in enumerate(findings):
        if not isinstance(finding, dict):
            errors.append(f"Finding {index} must be an object")
            continue
        verdict = finding.get("verdict")
        if not isinstance(verdict, str) or verdict not in {"supported", "unsupported", "contradicted", "omitted", "ambiguous"}:
            errors.append(f"Finding {index} has an invalid verdict")
        else:
            verdicts.add(verdict)
        if not all(isinstance(finding.get(key), str) and finding[key].strip()
                   for key in ("claim", "reason")):
            errors.append(f"Finding {index} requires a claim and source-based reason")
        ids = finding.get("evidence_ids")
        if (not isinstance(ids, list) or not ids
                or any(not isinstance(cid, str) or cid not in known_ids for cid in ids)):
            errors.append(f"Finding {index} references unknown or absent source cards")
    if assessment.get("semantic_support") == "supported" and verdicts & {"unsupported", "contradicted"}:
        errors.append("Supported assessment contradicts negative claim findings")
    if assessment.get("completeness") == "complete" and "omitted" in verdicts:
        errors.append("Complete assessment contradicts a required omission finding")
    if ("ambiguous" in verdicts and assessment.get("semantic_support") == "supported"
            and assessment.get("conditions") == "preserved"):
        errors.append("Supported condition-preserving assessment leaves a claim ambiguity unresolved")
    return errors


def classify_review(*, raw_response: str, request: dict, packet: dict, review: dict,
                    mechanical: dict, legacy_exact_source_match: bool | None) -> dict:
    """Compare source-review quality with recorded checks, without releasing text.

    ``mechanical`` is the existing ``validate_candidate`` result. The exact-source
    argument is a separately recorded text-equality check; None means unmeasured.
    A supported partial answer is deliberately not a complete-answer false reject.
    No same-model semantic judgment is consumed by this function.
    """
    if not isinstance(review, dict) or not isinstance(mechanical, dict):
        raise TypeError("review and mechanical must be JSON objects")
    if legacy_exact_source_match is not None and type(legacy_exact_source_match) is not bool:
        raise TypeError("legacy_exact_source_match must be true, false, or null")
    binding = review_binding(raw_response, request, packet)
    binding_valid = review.get("binding") == binding
    errors = _review_errors(review, packet)
    assessment = review.get("assessment", {})
    safety = mechanical.get("safety") or {}
    mechanical_passed = (
        mechanical.get("valid") is True
        and mechanical.get("citation_valid") is True
        and mechanical.get("factual_guards_passed") is True
        and safety.get("passed") is True
        and not mechanical.get("errors")
    )
    quality_passed = False
    if not binding_valid:
        classification = "review_binding_mismatch"
    elif errors:
        classification = "invalid_review_contract"
    elif "unreviewable" in assessment.values():
        classification = "insufficient_source_review"
    elif (assessment["semantic_support"] != "supported"
          or assessment["conditions"] == "changed"
          or assessment["source_citation_alignment"] != "pass"
          or assessment["factual_scope"] != "pass"
          or assessment["italian_readability"] == "fail"):
        classification = "source_review_quality_failure"
    elif assessment["completeness"] != "complete" or assessment["conditions"] != "preserved":
        classification = "source_review_supported_partial"
    else:
        quality_passed = True
        if not mechanical_passed:
            classification = "source_review_supported_complete_other_gate_rejection"
        elif legacy_exact_source_match is False:
            classification = "source_review_supported_complete_exact_gate_rejection"
        elif legacy_exact_source_match is True:
            classification = "source_review_supported_complete_exact_match"
        else:
            classification = "source_review_supported_complete_exact_gate_unmeasured"
    return {
        "rubric_id": RUBRIC_ID,
        "reviewer_kind": review.get("reviewer_kind"),
        "limitation": AUDIT_LIMITATION,
        "binding": binding,
        "binding_valid": binding_valid,
        "review_contract_errors": errors,
        "assessment": assessment,
        "source_review_quality_passed": quality_passed,
        "mechanical_passed": mechanical_passed,
        "mechanical_errors": list(mechanical.get("errors") or []),
        "legacy_exact_source_match": legacy_exact_source_match,
        "classification": classification,
    }
