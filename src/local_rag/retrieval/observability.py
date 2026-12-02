"""Allowlisted runtime summaries. No user text, model output or source bodies.

These observations describe existing decisions; they never participate in a
retrieval, validation or display decision. Historical result artifacts remain
unchanged and carry the full diagnostic records under their existing policy.
"""
from functools import wraps
from pathlib import Path
import re
from uuid import uuid4

from local_rag.core.observability import current_context, event, fingerprint, log_context, span

_SOURCE_FIELDS = ("chunk_id", "evidence_id", "card_id", "citation_id", "document_id",
                  "version_id", "generation_id", "revision", "pages", "rank", "score",
                  "rrf_rank", "rrf_score", "reranker_score", "branch_ranks", "authority",
                  "source_chunk_ids", "source_block_ids", "table_ids", "procedure_id")


def sources(records):
    return [{key: row[key] for key in _SOURCE_FIELDS if key in row}
            for row in (records or []) if isinstance(row, dict)]


def pipeline_observed(name):
    """Bind the project's sink without changing arguments or result contracts."""
    def decorate(function):
        @wraps(function)
        def wrapped(root, question, *args, **kwargs):
            value = question if isinstance(question, str) else question.get("question", "") if isinstance(question, dict) else ""
            with log_context(root=Path(root), request_id=current_context()["request_id"] or "CLI-" + uuid4().hex, sensitive_values=(value,)):
                with span(name, query_fingerprint=fingerprint(value)):
                    return function(root, question, *args, **kwargs)
        return wrapped
    return decorate


def validation_summary(checked, coverage_plan=None):
    """Keep dimensions independent; absent checks are not reported as passes."""
    if not isinstance(checked, dict):
        return {key: "not_executed" for key in ("schema", "mechanical", "citation", "safety", "scope", "completeness")}
    def state(value):
        return "passed" if value is True else "failed" if value is False else "not_executed"
    coverage = checked.get("evidence_coverage") or {}
    coverage_applicable = (coverage_plan or {}).get("applicable", coverage.get("applicable"))
    if coverage_applicable is None and "does not apply" in str(coverage.get("reason", "")):
        coverage_applicable = False
    result = {"schema": state(checked.get("schema_valid")),
              "mechanical": state(checked.get("mechanical_passed")),
              "citation": state(checked.get("citation_valid") if checked.get("schema_valid") is True else None),
              "safety": state((checked.get("safety") or {}).get("passed")),
              "scope": state((checked.get("scope") or {}).get("passed")),
              "completeness": "not_applicable" if coverage_applicable is False else state(coverage.get("passed")),
              "factual_correctness": "not_independently_verified",
              "complete_answer_certified": False,
              "accepted_by_automatic_checks": checked.get("valid"),
              "scope_categories": (checked.get("scope") or {}).get("categories", []),
              "missing_citation_ids": coverage.get("missing_card_ids", []),
              "missing_span_card_ids": coverage.get("missing_span_card_ids", []),
              "error_count": len(checked.get("errors", [])),
              "error_fingerprints": [fingerprint(str(value)) for value in checked.get("errors", [])]}
    result["reason_codes"] = [key + "_rejected" for key in ("schema", "mechanical", "citation", "safety", "scope", "completeness") if result[key] == "failed"]
    for value in checked.get("errors", []):
        for fragment, code in (("numeric values absent", "unsupported_numeric_value"),
                               ("technical identifiers absent", "unsupported_technical_identifier"),
                               ("Live availability", "document_only_availability_claim"),
                               ("equipment action/sequence/permission", "physical_action_exceeds_factual_summary"),
                               ("Unresolved source conflict", "unresolved_source_conflict"),
                               ("Missing or unavailable mandatory evidence", "missing_mandatory_evidence"),
                               ("required property", "invalid_output_schema")):
            if fragment in str(value) and code not in result["reason_codes"]:
                result["reason_codes"].append(code)
    return result


def _candidate_card_ids(result):
    """Model-selected IDs are untrusted even when the candidate was rejected."""
    candidate = (result.get("candidate_validation") or {}).get("candidate") or {}
    values = candidate.get("evidence_ids", []) if isinstance(candidate, dict) else []
    if not isinstance(values, list):
        values = [values]
    packet = result.get("packet") or {}
    card_map = packet.get("card_map") if isinstance(packet, dict) else None
    retained, rejected = [], []
    for value in values:
        valid = isinstance(value, str) and re.fullmatch(r"C[1-9][0-9]*", value)
        if valid and (not isinstance(card_map, dict) or value in card_map):
            retained.append(value)
        else:
            rejected.append(fingerprint(value if isinstance(value, str) else type(value).__name__))
    return {"cited_card_ids": retained, "rejected_card_id_count": len(rejected),
            "rejected_card_id_fingerprints": rejected}


def log_generation(result):
    """Candidate acceptance and verified fallback are deliberately separate."""
    checked = result.get("candidate_validation")
    checks = validation_summary(checked, result.get("evidence_coverage_plan"))
    event("generation.validation", level="WARNING" if checks.get("reason_codes") else "INFO",
          generation_id=result.get("generation_id"), checks=checks,
          citations=sources((checked or {}).get("citations")),
          **_candidate_card_ids(result))
    reason = "candidate_retained_for_review" if result.get("draft_response") is not None else "generation_not_attempted"
    if result.get("generation_error"):
        reason = "generation_failed"
    elif result.get("generation_skipped"):
        preflight = result.get("safety_preflight") or {}
        support = result.get("source_support_requirement") or {}
        coverage = result.get("evidence_coverage_plan") or {}
        reason = ("source_policy_block" if preflight.get("passed") is False else
                  "safety_critical_excerpts_required" if support.get("requires_excerpts") else
                  "mandatory_evidence_coverage_missing" if coverage.get("applicable") and not coverage.get("ready") else
                  "explicit_extractive_or_no_factual_evidence")
    answer = result.get("answer") or {}
    event("generation.outcome", level="WARNING" if reason == "generation_failed" or checks.get("reason_codes") else "INFO",
          status="failed" if result.get("generation_error") else "skipped" if result.get("generation_skipped") else "candidate" if result.get("draft_response") is not None else "not_executed",
          candidate_available=result.get("draft_response") is not None,
          candidate_accepted=checks.get("accepted_by_automatic_checks"), reason_code=reason,
          error_type=(result.get("generation_error") or {}).get("type"),
          answer_status=answer.get("status"), answer_mode=answer.get("mode"),
          citations=sources(answer.get("citations")), policy_citations=sources(answer.get("policy_citations")),
          limitation_count=len(answer.get("limitations", [])), escalation_count=len(answer.get("escalation", [])))
