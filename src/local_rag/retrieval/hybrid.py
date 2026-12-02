"""Controlled terminology expansion and rank-only fusion of two retrieval branches.

The original branch runs remain available as baselines. Query variants are
deduplicated inside each branch, so extra variants never count as extra RRF votes.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
import time

from local_rag.core.artifacts import read_json
from local_rag.core.observability import event, fingerprint, observed
from local_rag.retrieval.observability import sources
from local_rag.retrieval.spelling import spelling_hints
from local_rag.retrieval.normalization import NORMALIZATION_RULE, normalize_query


def validate_config(config: dict) -> dict:
    result = deepcopy(config)
    result.setdefault("typo_expansion", True)
    if type(result["typo_expansion"]) is not bool:
        raise ValueError("typo_expansion must be a boolean")
    if "resource_fallback" in result and type(result["resource_fallback"]) is not bool:
        raise ValueError("resource_fallback must be a boolean")
    for key, low, high in (("branch_top_k", 1, 100), ("rerank_pool", 1, 100),
                           ("final_top_k", 1, 100), ("rrf_k", 1, 10000),
                           ("max_query_variants", 1, 3), ("max_expansion_terms", 1, 32),
                           ("reranker_max_tokens", 32, 384)):
        value = result.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"{key} must be an integer from {low} to {high}")
    if result["final_top_k"] > result["rerank_pool"]:
        raise ValueError("final_top_k cannot exceed rerank_pool")
    if not isinstance(result.get("glossary"), list):
        raise ValueError("A reviewed bilingual glossary is required")
    for entry in result["glossary"]:
        if not isinstance(entry, dict) or set(entry) != {"it", "en"}:
            raise ValueError("Glossary entries contain only it/en term lists")
        if any(not isinstance(entry[lang], list) or not entry[lang]
               or any(not isinstance(term, str) or not term.strip() for term in entry[lang])
               for lang in ("it", "en")):
            raise ValueError("Glossary terms must be nonempty text")
        if any(re.search(r"\d", term) for lang in ("it", "en") for term in entry[lang]):
            raise ValueError("Glossary terms cannot introduce technical codes or numerical facts")
    return result


def load_config(root: Path, path: Path | None = None) -> dict:
    return validate_config(read_json(path or root / "config/hybrid.json"))


def technical_identifiers(text: str) -> list[str]:
    tokens = re.findall(r"[^\W_]+(?:[-./][^\W_]+)*", text, re.UNICODE)
    return list(dict.fromkeys(token for token in tokens
                              if any(c.isdigit() for c in token)
                              or (len(token) > 1 and token.isupper())))


def _contains_term(question: str, term: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", question, re.IGNORECASE))


def expand_question(question: str, config: dict) -> dict:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be nonempty text")
    config = validate_config(config)
    original_question = question
    question = normalize_query(question)
    lookup, suggestions = spelling_hints(question, config["glossary"]) if config["typo_expansion"] else (question, [])
    matches, additions = [], {"en": [], "it": []}
    for entry in config["glossary"]:
        matched = {lang: [term for term in entry[lang] if _contains_term(question, term)]
                   for lang in ("it", "en")}
        spelling_matched = {lang: [term for term in entry[lang]
                                  if term not in matched[lang] and _contains_term(lookup, term)]
                            for lang in ("it", "en")}
        if not any(matched.values()) and not any(spelling_matched.values()):
            continue
        match = {"matched": matched, "terms": deepcopy(entry)}
        if any(spelling_matched.values()):
            match["spelling_matched"] = spelling_matched
        matches.append(match)
        for lang in ("en", "it"):
            for term in entry[lang]:
                if not _contains_term(question, term) and term not in additions[lang]:
                    additions[lang].append(term)
    variants = [{"variant_id": "original", "question": question, "added_terms": []}]
    for lang in ("en", "it"):
        if len(variants) >= config["max_query_variants"]:
            break
        terms = additions[lang][:config["max_expansion_terms"]]
        if terms:
            variants.append({"variant_id": f"terms_{lang}",
                             "question": question + "\n" + " ; ".join(terms), "added_terms": terms})
    identifiers = technical_identifiers(question)
    if any(not variant["question"].startswith(question)
           or any(identifier not in variant["question"] for identifier in identifiers)
           for variant in variants):
        raise AssertionError("Query expansion changed original text or technical identifiers")
    event("query.expanded", level="DEBUG", query_fingerprint=fingerprint(original_question),
          retrieval_fingerprint=fingerprint(question), glossary_id=config.get("glossary_id"),
          normalization_changed=question != original_question, identifiers_preserved=True,
          spelling_suggestion_count=len(suggestions),
          variants=[{"variant_id": row["variant_id"], "fingerprint": fingerprint(row["question"]),
                     "added_terms": row["added_terms"]} for row in variants])
    return {"glossary_id": config.get("glossary_id"), "original_question": original_question,
            "retrieval_question": question,
            "normalization": {"rule": NORMALIZATION_RULE, "changed": question != original_question},
            "identifiers": identifiers, "identifiers_preserved": True,
            "matches": matches, "variants": variants,
            "spelling_suggestions": suggestions,
            "spelling_suggestion_offsets": "retrieval_question",
            "interpretation": "Query-only terminology; never source evidence"}


def merge_variants(runs: list[dict], *, top_k: int, prefer_expanded=False) -> list[dict]:
    """One branch list, ordered by each chunk's best 1-based variant rank."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    # When spelling hints were needed, break equal-rank ties in favor of
    # expanded searches. Keep every original hit and its rank, but avoid giving
    # a noisy misspelled baseline permanent precedence over corrected terms.
    if prefer_expanded:
        runs = sorted(runs, key=lambda run: run.get("variant_id") == "original")
    winners: dict[str, dict] = {}
    for variant_index, run in enumerate(runs):
        seen = set()
        for rank, candidate in enumerate(run["results"], 1):
            identifier = candidate["chunk_id"]
            if identifier in seen:
                continue
            seen.add(identifier)
            key = (rank, variant_index, identifier)
            if identifier not in winners:
                winners[identifier] = {"candidate": deepcopy(candidate), "key": key, "variant_ranks": []}
            record = winners[identifier]
            record["variant_ranks"].append({"variant_id": run.get("variant_id", str(variant_index)), "rank": rank})
            if key < record["key"]:
                record["candidate"], record["key"] = deepcopy(candidate), key
    selected = sorted(winners.values(), key=lambda record: record["key"])[:top_k]
    return [{**record["candidate"], "rank": rank, "best_variant_rank": record["key"][0],
             "variant_ranks": record["variant_ranks"]}
            for rank, record in enumerate(selected, 1)]


@observed("retrieval.rrf")
def reciprocal_rank_fusion(branches: dict[str, list[dict]], *, k=60, top_k=30) -> list[dict]:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("RRF k must be a positive integer")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("RRF top_k must be a positive integer")
    merged = {}
    for branch, records in branches.items():
        seen = set()
        rank = 0
        # Ranking comes from list position; candidate raw-score scales never mix.
        for candidate in records:
            identifier = candidate["chunk_id"]
            if identifier in seen:
                continue
            seen.add(identifier)
            rank += 1
            if identifier not in merged:
                merged[identifier] = {"candidate": deepcopy(candidate), "score": 0.0, "ranks": {}}
            record = merged[identifier]
            if record["candidate"].get("version_id") != candidate.get("version_id"):
                raise ValueError("RRF chunk identity has conflicting versions")
            record["score"] += 1.0 / (k + rank)
            record["ranks"][branch] = rank
    ranked = sorted(merged.items(), key=lambda pair: (-pair[1]["score"], pair[0]))[:top_k]
    result = [{**record["candidate"], "rank": rank, "score": record["score"],
             "rrf_rank": rank, "rrf_score": record["score"], "branch_ranks": record["ranks"], "rrf_k": k}
            for rank, (_, record) in enumerate(ranked, 1)]
    event("retrieval.rrf_results", level="DEBUG", k=k, top_k=top_k, results=sources(result),
          branch_counts={key: len(rows) for key, rows in branches.items()})
    return result


@observed("retrieval.hybrid")
def collect_candidates(snapshot, question: str, embedder, config: dict,
                       *, document_ids=None, scope=None) -> dict:
    config = validate_config(config)
    expansion = expand_question(question, config)
    started = time.perf_counter()
    runs = {"lexical": [], "semantic": []}
    for variant in expansion["variants"]:
        for method in ("lexical", "semantic"):
            run = snapshot.retrieve(variant["question"], method=method, embedder=embedder,
                                    top_k=config["branch_top_k"], document_ids=document_ids, scope=scope)
            runs[method].append({**run, "variant_id": variant["variant_id"]})
    branches = {method: merge_variants(variant_runs, top_k=config["branch_top_k"],
                                      prefer_expanded=bool(expansion["spelling_suggestions"]))
                for method, variant_runs in runs.items()}
    fused = reciprocal_rank_fusion(branches, k=config["rrf_k"], top_k=config["rerank_pool"])
    return {"question": question, "generation_id": snapshot.generation_id, "config": config,
            "expansion": expansion, "baselines": {method: variant_runs[0] for method, variant_runs in runs.items()},
            "variant_runs": runs, "branches": branches, "rrf": fused,
            "seconds": time.perf_counter() - started}


@observed("retrieval.lexical_fallback")
def collect_lexical_candidates(snapshot, question: str, config: dict,
                               *, document_ids=None, scope=None) -> dict:
    """Explicit degraded retrieval; no semantic scores or RRF are invented.

    Expanded terms take precedence on equal-rank ties in this mode so a clipped
    original query does not permanently outrank its useful bilingual terms.
    Original BM25 results remain separately recorded, and safety input is raw.
    """
    started = time.perf_counter()
    config = validate_config(config)
    expansion = expand_question(question, config)
    runs = [{**snapshot.retrieve(variant["question"], method="lexical", embedder=None,
                                 top_k=config["branch_top_k"], document_ids=document_ids, scope=scope),
             "variant_id": variant["variant_id"]} for variant in expansion["variants"]]
    ranked = merge_variants(runs, top_k=config["branch_top_k"], prefer_expanded=True)
    return {"question": question, "generation_id": snapshot.generation_id, "config": config,
            "expansion": expansion, "mode": "lexical_fallback", "semantic_available": False,
            "baselines": {"lexical": runs[0]}, "variant_runs": {"lexical": runs},
            "branches": {"lexical": ranked}, "rrf": [], "seconds": time.perf_counter() - started}
