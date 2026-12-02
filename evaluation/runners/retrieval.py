"""Score recorded local retrieval outputs; never generate queries or answers.

The annotations are source selectors for a small development smoke set. A hit
means an annotated evidence group is represented, not that a safe answer or a
complete procedure was retrieved. No models or retrieval adapters are imported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import unicodedata
from pathlib import Path
from typing import Any


def _normalize(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def _identifiers(values: list[Any]) -> set[str]:
    pattern = r"(?<![\w-])(?:io-\d{2}(?:-[a-z])?|p-\d{2}|\d+(?:\.\d+)*(?:-[a-z])?)(?![\w-])"
    return {identifier for value in values for identifier in re.findall(pattern, _normalize(value))}


def _structural_match(values: list[Any], required: list[str], *, descendants: bool = False) -> bool:
    identifiers = _identifiers(values)
    for wanted in map(_normalize, required):
        if wanted in identifiers:
            return True
        if descendants and any(found.startswith(wanted + ".") or found.startswith(wanted + "-")
                               for found in identifiers):
            return True
    return False


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _match_selector(selector: dict[str, Any], chunk: dict[str, Any]) -> bool:
    if chunk.get("document_id") != selector["document_id"]:
        return False
    pages = set(_as_list(chunk.get("pages", chunk.get("page"))))
    if selector.get("pages_any") and not pages.intersection(selector["pages_any"]):
        return False
    section_values = _as_list(chunk.get("section")) + _as_list(chunk.get("section_ids"))
    if selector.get("section_ids") and not _structural_match(section_values, selector["section_ids"], descendants=True):
        return False
    procedure_values = _as_list(chunk.get("procedure_id")) + _as_list(chunk.get("procedure_ids"))
    if selector.get("procedure_ids") and not _structural_match(procedure_values, selector["procedure_ids"]):
        return False
    if selector.get("step_numbers_any") and not set(_as_list(chunk.get("step_numbers"))).intersection(selector["step_numbers_any"]):
        return False

    text = _normalize(chunk.get("text", ""))
    if selector.get("table_ids"):
        # Prefer extracted table identity. Legacy chunks can use the visible
        # source title, but still must satisfy their row/content audit needles.
        table_values = _as_list(chunk.get("table_ids")) + _as_list(chunk.get("table_id"))
        if not table_values:
            table_values = [chunk.get("heading", ""), chunk.get("embedding_text", ""), chunk.get("text", "")]
        if not _structural_match(table_values, selector["table_ids"]):
            return False
    if not all(_normalize(needle) in text for needle in selector.get("needles_all", [])):
        return False
    if selector.get("needles_any") and not any(_normalize(needle) in text for needle in selector["needles_any"]):
        return False
    return True


def matches_target(target: dict[str, Any], chunk: dict[str, Any]) -> bool:
    """Return whether a retrieved chunk satisfies an annotated source selector."""
    return any(_match_selector(selector, chunk) for selector in target["selectors"])


def _dataset_questions(dataset: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    questions = dataset["questions"] if isinstance(dataset, dict) else dataset
    ids = [question["question_id"] for question in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Dataset contains duplicate question IDs")
    for question in questions:
        targets = question["evidence_targets"]
        if not any(target["role"] == "primary" for target in targets):
            raise ValueError(f"Question {question['question_id']} has no primary evidence target")
        if any(target["role"] not in {"primary", "dependency"} for target in targets):
            raise ValueError("Unsupported evidence target role")
        if len({target["target_id"] for target in targets}) != len(targets):
            raise ValueError("Duplicate target IDs within a question")
    return questions


def evaluate_results(
    dataset: dict[str, Any] | list[dict[str, Any]],
    runs: list[dict[str, Any]],
    ks: tuple[int, ...] = (5, 8),
) -> dict[str, Any]:
    """Evaluate supplied rankings, preserving measured failures and missing runs.

    Each run is {question_id, question, method, generation_id, results:[chunks]}.
    Results must already be in rank order. Scores do not affect annotation
    matching and are not recalibrated here. Methods must use one generation.
    """
    if not ks or any(not isinstance(k, int) or isinstance(k, bool) or k <= 0 for k in ks):
        raise ValueError("ks must contain positive integer cutoffs")
    ks = tuple(sorted(set(ks)))
    questions = _dataset_questions(dataset)
    lookup = {question["question_id"]: question for question in questions}
    expected_versions = {
        source["document_id"]: f"{source['document_id']}:{source['sha256']}"
        for source in dataset.get("corpus_sources", [])
    } if isinstance(dataset, dict) else {}
    canonical = json.dumps(dataset, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    generations: set[str] = set()

    for run in runs:
        question_id = run["question_id"]
        if question_id not in lookup:
            raise ValueError(f"Unknown question ID: {question_id}")
        question = lookup[question_id]
        if run.get("question") != question["question"]:
            raise ValueError(f"Question wording differs from the original: {question_id}")
        method = run["method"]
        if not isinstance(method, str) or not method:
            raise ValueError("Each run must identify its retrieval method")
        key = (method, question_id)
        if key in seen:
            raise ValueError(f"Duplicate run: {key}")
        seen.add(key)
        generation_id = run.get("generation_id")
        if not isinstance(generation_id, str) or not generation_id:
            raise ValueError("Each run must pin a corpus generation")
        generations.add(generation_id)
        if len(generations) > 1:
            raise ValueError("Cannot compare rankings from mixed corpus generations")
        results = run["results"]
        if not isinstance(results, list):
            raise ValueError("results must be a ranked list")
        chunk_ids = [chunk.get("chunk_id") for chunk in results]
        if any(not chunk_id for chunk_id in chunk_ids) or len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Ranking contains missing or duplicate chunk IDs")
        invalid_version_ranks: list[int] = []
        target_matches = []
        for rank, chunk in enumerate(results, 1):
            if "rank" in chunk and chunk["rank"] != rank:
                raise ValueError("Explicit ranks must agree with list order")
            if "score" in chunk and not math.isfinite(float(chunk["score"])):
                raise ValueError("Ranking score is not finite")
            expected = expected_versions.get(chunk.get("document_id"))
            if expected_versions and (not expected or chunk.get("version_id") != expected):
                invalid_version_ranks.append(rank)
        for target in question["evidence_targets"]:
            ranks = [rank for rank, chunk in enumerate(results, 1)
                     if rank not in invalid_version_ranks and matches_target(target, chunk)]
            target_matches.append({
                "target_id": target["target_id"], "role": target["role"],
                "label": target["label"], "ranks": ranks,
                "chunk_ids": [results[rank - 1]["chunk_id"] for rank in ranks],
            })
        primary = [match for match in target_matches if match["role"] == "primary"]
        dependencies = [match for match in target_matches if match["role"] == "dependency"]
        relevant_ranks = sorted({rank for match in primary for rank in match["ranks"]})
        metrics: dict[str, Any] = {}
        for k in ks:
            primary_matched = [match["target_id"] for match in primary if any(rank <= k for rank in match["ranks"])]
            dependency_matched = [match["target_id"] for match in dependencies if any(rank <= k for rank in match["ranks"])]
            metrics[str(k)] = {
                "hit": bool(primary_matched),
                "primary_groups_matched": len(primary_matched), "primary_groups_total": len(primary),
                "primary_evidence_coverage": len(primary_matched) / len(primary),
                "all_primary_groups_represented": len(primary_matched) == len(primary),
                "primary_target_ids": primary_matched,
                "dependency_groups_matched": len(dependency_matched), "dependency_groups_total": len(dependencies),
                "dependency_evidence_coverage": len(dependency_matched) / len(dependencies) if dependencies else None,
                "dependency_target_ids": dependency_matched,
                "missing_primary_target_ids": [match["target_id"] for match in primary if match["target_id"] not in primary_matched],
                "missing_dependency_target_ids": [match["target_id"] for match in dependencies if match["target_id"] not in dependency_matched],
            }
        rows.append({
            "question_id": question_id, "question": question["question"], "method": method,
            "generation_id": generation_id, "retrieved_count": len(results),
            "first_relevant_rank": relevant_ranks[0] if relevant_ranks else None,
            "invalid_source_version_ranks": invalid_version_ranks,
            "metrics_at_k": metrics, "target_matches": target_matches,
        })

    methods: dict[str, Any] = {}
    for method in sorted({row["method"] for row in rows}):
        selected = [row for row in rows if row["method"] == method]
        present = {row["question_id"] for row in selected}
        metrics = {}
        for k in ks:
            values = [row["metrics_at_k"][str(k)] for row in selected]
            dependency_coverages = [value["dependency_evidence_coverage"] for value in values
                                   if value["dependency_evidence_coverage"] is not None]
            metrics[str(k)] = {
                "questions_with_primary_hit": sum(value["hit"] for value in values),
                "questions_evaluated": len(selected),
                "hit_rate": sum(value["hit"] for value in values) / len(selected),
                "macro_primary_evidence_coverage": statistics.mean(value["primary_evidence_coverage"] for value in values),
                "questions_with_all_primary_groups": sum(value["all_primary_groups_represented"] for value in values),
                "macro_dependency_evidence_coverage": statistics.mean(dependency_coverages) if dependency_coverages else None,
            }
        methods[method] = {
            "questions_evaluated": len(selected), "dataset_question_count": len(questions),
            "complete_dataset_run": len(selected) == len(questions),
            "missing_question_ids": [question["question_id"] for question in questions if question["question_id"] not in present],
            "metrics_at_k": metrics,
        }
    return {
        "schema_version": 1, "dataset_id": dataset.get("dataset_id") if isinstance(dataset, dict) else None,
        "dataset_content_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
        "generation_id": next(iter(generations), None), "cutoffs": list(ks),
        "annotation_scope": dataset.get("annotation_scope", "") if isinstance(dataset, dict) else "",
        "metric_definition": "Hit means any primary source group is represented. Evidence coverage is matched annotated groups / annotated groups. Dependency coverage is diagnostic and uses selected targets only. None measures full procedure completeness, answer accuracy, citation support, or safety.",
        "comparison_scope": "User-provided annotations; no automatic held-out claim or answer-quality measurement.",
        "methods": methods, "per_question": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/evaluation/questions.json"))
    parser.add_argument("--results", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text())
    runs = []
    for path in args.results:
        payload = json.loads(path.read_text())
        if isinstance(payload, list):
            runs.extend(payload)
        elif "runs" in payload:
            runs.extend(payload["runs"])
        else:
            runs.append(payload)
    result = evaluate_results(dataset, runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "methods": result["methods"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
