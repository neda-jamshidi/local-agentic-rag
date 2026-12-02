"""Read-only, session-bound projection of experimental generation artifacts.

The caller must validate checkpoint ownership before calling this module.
Nothing here changes the primary answer, validates semantic support, runs a
model, or promotes a candidate to maintenance advice.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import stat


_STATES = {"not_requested", "unavailable", "skipped", "generation_failed", "rejected", "candidate"}
_CHECKS = {"passed", "failed", "not_run"}
_FIELDS = {"model", "requested", "state", "inference_attempted", "candidate_text", "evidence_ids",
           "validation", "reasons", "text_withheld"}
_CARD = re.compile(r"C[1-9][0-9]{0,3}\Z")
_REQUEST = re.compile(r"REQ-[a-f0-9]{32}\Z")
_MAX_FILE_BYTES = 2 * 1024 * 1024
_MAX_TEXT = 4000
_MAX_REASON = 240
_MAX_REASONS = 12


def validate_generation_diagnostics(value):
    """Validate the entire public allowlist; return it without modifying it."""
    def require(condition):
        if not condition:
            raise ValueError("Invalid generation diagnostic projection")

    require(type(value) is dict and set(value) == _FIELDS)
    require(value["model"] == "qwen3" and type(value["requested"]) is bool)
    require(type(value["state"]) is str and value["state"] in _STATES)
    require(value["inference_attempted"] is None or type(value["inference_attempted"]) is bool)
    require(type(value["text_withheld"]) is bool)
    checks = value["validation"]
    require(type(checks) is dict and {"mechanical", "citations", "safety", "factual_support"} <= set(checks)
            and set(checks) <= {"mechanical", "citations", "safety", "factual_support", "scope", "source_grounding", "evidence_coverage"})
    if "scope" in checks:
        require(type(checks["scope"]) is str and checks["scope"] in _CHECKS)
    if "source_grounding" in checks:
        require(type(checks["source_grounding"]) is str and checks["source_grounding"] in _CHECKS)
    if "evidence_coverage" in checks:
        require(type(checks["evidence_coverage"]) is str and checks["evidence_coverage"] in _CHECKS)
    require(all(type(checks[key]) is str and checks[key] in _CHECKS
                for key in ("mechanical", "citations", "safety")))
    require(checks["factual_support"] == "unverified")
    ids, reasons, text = value["evidence_ids"], value["reasons"], value["candidate_text"]
    require(type(ids) is list and len(ids) <= 32)
    require(all(type(identifier) is str and _CARD.fullmatch(identifier) for identifier in ids))
    require(len(set(ids)) == len(ids))
    require(type(reasons) is list and len(reasons) <= _MAX_REASONS)
    require(all(type(reason) is str and 0 < len(reason) <= _MAX_REASON
                and not any(ord(char) < 32 for char in reason) for reason in reasons))
    if value["state"] == "candidate":
        require(value["requested"] and value["inference_attempted"] is True and not value["text_withheld"])
        require(type(text) is str and bool(text.strip()) and len(text) <= _MAX_TEXT and bool(ids))
        require(not any(ord(char) < 32 and char not in "\n\t" for char in text))
        require(all(checks[key] == "passed" for key in ("mechanical", "citations", "safety")))
        require("scope" not in checks or checks["scope"] == "passed")
        require("source_grounding" not in checks or checks["source_grounding"] == "passed")
        require("evidence_coverage" not in checks or checks["evidence_coverage"] == "passed")
    else:
        require(text is None and ids == [])
        if value["state"] == "not_requested":
            require(value["requested"] is False and value["inference_attempted"] is False
                    and value["text_withheld"] is False)
            require(all(checks[key] == "not_run" for key in ("mechanical", "citations", "safety")))
        else:
            require(value["requested"] is True)
        if value["state"] == "rejected":
            require(value["inference_attempted"] is True and value["text_withheld"] is True)
    return value


def _base(requested, state, reason, *, attempted=None):
    return {"model": "qwen3", "requested": requested, "state": state,
            "inference_attempted": attempted, "candidate_text": None, "evidence_ids": [],
            "validation": {"mechanical": "not_run", "citations": "not_run", "safety": "not_run",
                           "factual_support": "unverified"},
            "reasons": [reason], "text_withheld": False}


def _object_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate artifact key")
        result[key] = value
    return result


def _read_at(directory_fd, name):
    descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
    with os.fdopen(descriptor, "rb") as stream:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > _MAX_FILE_BYTES:
            raise ValueError("Artifact size or type is invalid")
        raw = stream.read(_MAX_FILE_BYTES + 1)
    if len(raw) > _MAX_FILE_BYTES:
        raise ValueError("Artifact exceeds read limit")
    result = json.loads(raw, object_pairs_hook=_object_pairs)
    if type(result) is not dict:
        raise ValueError("Artifact is not an object")
    return result


def _bound_packet(packet, question, generation):
    return (type(packet) is dict and packet.get("question") == question
            and packet.get("generation_id") == generation)


def _check(value):
    return "passed" if value is True else "failed" if value is False else "not_run"


def _safe_reason(value):
    """Never forward arbitrary validator exception text, which may quote a draft."""
    if type(value) is not str or not value:
        return "Validation details are unavailable."
    first = value.splitlines()[0][:_MAX_REASON]
    from local_rag.generation.safety_source_support import SOURCE_SUPPORT_REASON
    from local_rag.generation.evidence_coverage import COVERAGE_REASON
    known = (
        SOURCE_SUPPORT_REASON,
        COVERAGE_REASON,
        "Answer introduces numeric values absent from cited sources",
        "Answer introduces technical identifiers absent from cited sources",
        "Live availability cannot be established by the document-only pipeline",
        "Generated equipment action/sequence/permission exceeds a factual summary",
        "Generated answer adds unrequested operational detail",
        "Unresolved source conflict; no generated operational guidance",
        "Missing or unavailable mandatory evidence",
        "No nonempty answer with evidence references",
        "Citation ID is not an available evidence card",
        "Citation IDs must be a list of card identifiers",
        "Model output did not finish normally; do not display as a validated answer",
        "Server prompt token count differs from the verified local chat template; truncation cannot be excluded",
        "Server prompt accounting violates the requested context budget",
        "Explicit extractive-only mode",
        "No factual cards",
    )
    for message in known:
        if first in {message, "ValueError: " + message}:
            return message
    if first.startswith("Unload LM Studio models before BGE inference:"):
        return "Generation was blocked before inference by an already loaded LM Studio model (shared check: Unload LM Studio models before BGE inference)."
    if first == "Cannot verify LM Studio model state. Make its local API reachable with all models unloaded before BGE inference.":
        return "The local LM Studio model state could not be verified."
    if first.startswith("JSONDecodeError:"):
        return "The model output could not be parsed as valid JSON; candidate text is withheld."
    if first.startswith("ValidationError:"):
        return "The model output did not satisfy the required JSON schema; candidate text is withheld."
    if first.startswith("ValueError: Unknown evidence") or first.startswith("ValueError: Unknown card"):
        return "The model cited an unknown evidence identifier; candidate text is withheld."
    return "Validation or generation failed; unsafe or private diagnostic details are withheld."


def _mechanical_status(checked):
    """Report schema/numeric guards, never the aggregate release decision.

    Historical files keep their recorded safety verdict. Derive only checks
    established by their saved fields; do not revalidate or promote old drafts.
    """
    if "mechanical_passed" in checked:
        return _check(checked["mechanical_passed"])
    if checked.get("factual_guards_passed") is True:
        return "passed"
    if (checked.get("valid") is False and checked.get("candidate") is None
            or checked.get("citation_valid") is True and checked.get("factual_guards_passed") is False):
        return "failed"
    return "not_run"


def _project(output, request, question):
    generation = request["generation_id"]
    if (output.get("status") != "ok" or output.get("stage") != "generate"
            or output.get("model_alias") != "qwen3" or output.get("generation_id") != generation
            or not _bound_packet(output.get("packet"), question, generation)):
        raise ValueError("Generation identity unavailable")
    prepared = output.get("request")
    if prepared is not None and (type(prepared) is not dict
                                or not _bound_packet(prepared.get("packet"), question, generation)):
        raise ValueError("Prepared request identity differs")
    metrics = output.get("model_metrics")
    if type(metrics) is dict and metrics.get("model_alias", "qwen3") != "qwen3":
        raise ValueError("Model identity differs")
    response = output.get("draft_response")
    if response is not None and type(response) is not dict:
        raise ValueError("Response shape differs")
    attempted = True if response is not None else (
        bool(metrics["requests"]) if type(metrics) is dict and type(metrics.get("requests")) is list else None)
    result = _base(True, "unavailable", "Generation diagnostics are incomplete.", attempted=attempted)
    checked = output.get("candidate_validation")
    checked = checked if type(checked) is dict else {}
    safety = checked.get("safety")
    safety = safety if type(safety) is dict else {}
    result["validation"].update(mechanical=_mechanical_status(checked),
                                citations=_check(checked.get("citation_valid")), safety=_check(safety.get("passed")))
    if "scope" in checked:
        scope = checked["scope"]
        result["validation"]["scope"] = _check(scope.get("passed") if type(scope) is dict else None)
    # Current display restriction is separate from recorded historical checks.
    # Re-evaluate only this conservative scope policy; never rewrite or promote
    # an old verdict, claim entailment, or change its verified primary answer.
    from local_rag.generation.safety_source_support import source_support_requirement
    support_requirement = source_support_requirement(output["packet"])
    if support_requirement["requires_excerpts"]:
        result["validation"]["source_grounding"] = "failed"
    from local_rag.generation.evidence_coverage import build_coverage_plan, coverage_decision
    coverage_plan = build_coverage_plan(output["packet"])
    coverage = None
    if coverage_plan["applicable"]:
        if isinstance(checked.get("candidate"), dict):
            # Use the full retained source manifest, not the model's citation
            # subset or a historical aggregate pass. No historical file changes.
            coverage = coverage_decision(coverage_plan, checked["candidate"])
            result["validation"]["evidence_coverage"] = _check(coverage["passed"])
        else:
            result["validation"]["evidence_coverage"] = (
                "failed" if not coverage_plan["ready"] or
                (prepared or {}).get("coverage_omitted_card_ids") else "not_run")
    result["text_withheld"] = response is not None
    error = output.get("generation_error")
    if error is not None:
        result.update(state="generation_failed", reasons=[_safe_reason(error.get("message") if type(error) is dict else None)])
    elif output.get("generation_skipped"):
        result.update(state="skipped", reasons=[_safe_reason(output["generation_skipped"])])
        if response is None:
            result["inference_attempted"] = False
        preflight = output.get("safety_preflight")
        if type(preflight) is dict:
            result["validation"]["safety"] = _check(preflight.get("passed"))
    elif response is None:
        pass
    else:
        result.update(state="rejected", reasons=["Candidate withheld: required generation, citation or safety checks did not all pass."])
        errors = checked.get("errors")
        if type(errors) is list:
            result["reasons"].extend(_safe_reason(item) for item in errors[:_MAX_REASONS - 2])
        if response.get("error") is not None:
            result["reasons"].append(_safe_reason(response["error"]))
        candidate, answer = checked.get("candidate"), output.get("answer")
        preflight = output.get("safety_preflight")
        permitted = (checked.get("valid") is True and checked.get("citation_valid") is True
                     and not support_requirement["requires_excerpts"]
                     and (not coverage_plan["applicable"] or coverage is not None and coverage["passed"])
                     and checked.get("factual_guards_passed") is True and safety.get("passed") is True
                     and _mechanical_status(checked) == "passed"
                     and ("scope" not in checked or result["validation"]["scope"] == "passed")
                     and checked.get("errors") == [] and type(preflight) is dict and preflight.get("passed") is True
                     and type(answer) is dict and answer.get("generated") is False and answer.get("operational") is False
                     and answer.get("status") in {"partial", "answered"} and response.get("error") is None
                     and type(candidate) is dict and set(candidate) == {"answer_it", "evidence_ids"})
        if permitted:
            raw = response.get("content")
            # Bind the validated object to the actual response, without exposing raw JSON.
            if type(raw) is str and len(raw) <= 16384 and json.loads(raw, object_pairs_hook=_object_pairs) == candidate:
                result.update(state="candidate", candidate_text=candidate["answer_it"],
                              evidence_ids=list(candidate["evidence_ids"]), text_withheld=False,
                              reasons=["Experimental candidate: mechanical, citation and safety checks passed; factual support remains unverified."])
    if support_requirement["requires_excerpts"]:
        result["reasons"].insert(0, support_requirement["reason"])
    if coverage is not None and not coverage["passed"]:
        result["reasons"].insert(0, coverage["reason"])
        for field, label in (("missing_card_ids", "Missing required citations: "),
                             ("missing_span_card_ids", "Missing or altered required source content: ")):
            ids = [cid for cid in coverage.get(field, []) if isinstance(cid, str) and _CARD.fullmatch(cid)]
            if ids:
                result["reasons"].append(label + ", ".join(dict.fromkeys(ids))[:150])
    result["reasons"] = list(dict.fromkeys(result["reasons"]))[:_MAX_REASONS]
    return validate_generation_diagnostics(result)


def read_generation_diagnostics(root: Path, request_id: str, *, requested: bool, question: str) -> dict:
    """Read only fixed artifacts after the caller checks request/session ownership.

    Any missing, malformed, oversized, symlinked or mismatched artifacts yield
    an unavailable projection. No artifact contents appear in such errors.
    """
    if requested is False:
        return _base(False, "not_requested", "Experimental Qwen3 generation was not requested.", attempted=False)
    unavailable = _base(True, "unavailable", "Generation diagnostics are unavailable or could not be safely matched to this request.")
    descriptors = []
    try:
        if (requested is not True or type(request_id) is not str or not _REQUEST.fullmatch(request_id)
                or type(question) is not str or not question.strip() or len(question) > 2000):
            return unavailable
        # dir_fd plus O_NOFOLLOW confines each hop and prevents path/symlink traversal.
        current = os.open(Path(root).resolve(strict=True), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        descriptors.append(current)
        for component in ("artifacts", "phase4", "runs", request_id):
            current = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
            descriptors.append(current)
        request = _read_at(current, "request.json")
        generation = request.get("generation_id")
        if (request.get("question") != question or type(generation) is not str or not generation
                or len(generation) > 200 or request.get("model_alias", "qwen3") != "qwen3"):
            return unavailable
        try:
            output = _read_at(current, "generate-output.json")
        except FileNotFoundError:
            result = _read_at(current, "result.json")
            if (result.get("question") != question or result.get("generation_id") != generation
                    or result.get("model_alias", "qwen3") != "qwen3"):
                return unavailable
            if result.get("error"):
                return _base(True, "generation_failed", "The pipeline did not provide a generation result; no candidate is available.")
            return unavailable
        return _project(output, request, question)
    except (OSError, ValueError, TypeError, KeyError, RecursionError, OverflowError):
        return unavailable
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)
