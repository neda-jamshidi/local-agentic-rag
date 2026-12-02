"""Structure-aware chunks with explicit token budgets and source spans.

The tokenizer's count(text) must include the model's special tokens. Chunking is
lossless at source-segment level; overlong prose/steps have explicit continuation
spans, while a table row that cannot fit with its headers fails visibly.
"""
from __future__ import annotations

from local_rag.core.observability import event, observed

import hashlib
import json
import re
from typing import Any


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _unique(items: list) -> list:
    seen, result = set(), []
    for item in items:
        key = json.dumps(item, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            result.append(item)
            seen.add(key)
    return result


def _context(document: dict, block: dict) -> str:
    heading = block.get("heading") or document["title"]
    procedure_heading = block.get("procedure_heading")
    if procedure_heading and procedure_heading != heading and not block.get("table_id"):
        heading = f"{procedure_heading} — {heading}"
    return f"{document['document_id']} rev. {document['revision']} | {heading}"


def _render(atoms: list[dict], with_context: bool = True) -> str:
    body = "\n".join(atom["text"].strip() for atom in atoms)
    if atoms[0].get("headers"):
        body = " | ".join(atoms[0]["headers"]) + "\n" + body
    return (atoms[0]["context"] + "\n" + body) if with_context else body


def _spans(text: str, fits) -> list[tuple[int, int]]:
    """Split at whitespace boundaries without changing the original text."""
    if fits(text):
        return [(0, len(text))]
    positions = [match.end() for match in re.finditer(r"\s+", text)] + [len(text)]
    spans, start = [], 0
    while start < len(text):
        candidates = [end for end in positions if end > start]
        lo, hi, chosen = 0, len(candidates)-1, None
        while lo <= hi:
            middle = (lo+hi)//2
            if fits(text[start:candidates[middle]]):
                chosen = candidates[middle]
                lo = middle+1
            else:
                hi = middle-1
        if chosen is None:
            raise ValueError("A source token or context exceeds the embedding budget; no truncation was performed")
        spans.append((start, chosen))
        start = chosen
    return spans


@observed("ingestion.chunk")
def chunk_document(document: dict, tokenizer, max_tokens: int = 256, overlap_tokens: int = 40) -> list[dict]:
    if max_tokens < 16 or overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("Invalid token/overlap limits")
    if document.get("ingestion_status") == "needs_review":
        raise ValueError("Extraction has unresolved warnings; review before chunking/indexing")
    config_id = f"structure-v1:max{max_tokens}:overlap{overlap_tokens}:whole-table-rows"
    atoms, pending_headings = [], []
    for block in document["blocks"]:
        if block["kind"] == "heading":
            pending_headings.append(block)
            continue
        context = _context(document, block)
        key = (block["section"], block.get("procedure_id"), "table" if block["kind"] == "table" else "procedure" if block["kind"] == "procedure_step" else "prose", block.get("table_id"))
        base = {"context": context, "key": key, "block": block, "heading_blocks": pending_headings,
                "overlap": False, "headers": block.get("headers")}
        pending_headings = []
        if block["kind"] == "table":
            for row_index, row in enumerate(block["rows"], 1):
                text = " | ".join(row)
                atom = {**base, "text": text, "start": 0, "end": len(text), "row_index": row_index,
                        "row_values": row, "fragment_index": 1, "fragment_count": 1}
                if tokenizer.count(_render([atom])) > max_tokens:
                    raise ValueError(f"Table {block.get('table_id')} row {row_index} exceeds {max_tokens} tokens with headers; no truncation was performed")
                atoms.append(atom)
        else:
            text = block["text"]
            bounds = _spans(text, lambda part: tokenizer.count(context+"\n"+part.strip()) <= max_tokens)
            for index, (start, end) in enumerate(bounds, 1):
                atoms.append({**base, "text": text[start:end], "start": start, "end": end,
                              "fragment_index": index, "fragment_count": len(bounds)})
    if pending_headings:
        # A trailing heading remains evidence; never silently drop it.
        for block in pending_headings:
            atom = {"context": _context(document, block), "key": (block["section"], None, "heading", None),
                    "block": block, "heading_blocks": [], "overlap": False, "headers": None,
                    "text": block["text"], "start": 0, "end": len(block["text"]), "fragment_index": 1, "fragment_count": 1}
            if tokenizer.count(_render([atom])) > max_tokens:
                raise ValueError("Trailing heading exceeds embedding budget")
            atoms.append(atom)
    chunks, group = [], []

    def flush() -> None:
        if not group:
            return
        block = group[0]["block"]
        source_segments, reference_records, source_blocks = [], [], []
        for atom in group:
            source = atom["block"]
            source_blocks.append(source)
            reference_records.extend(source["references"])
            source_segments.append({"block_id": source["block_id"], "page": source["page"],
                                    "bbox": source.get("row_bboxes", [])[atom["row_index"]-1] if atom.get("row_index") else source["bbox"],
                                    "char_start": atom["start"], "char_end": atom["end"],
                                    "source_text": atom["text"], "row_index": atom.get("row_index"),
                                    "headers": atom.get("headers"), "row_values": atom.get("row_values"),
                                    "fragment_index": atom["fragment_index"], "fragment_count": atom["fragment_count"],
                                    "role": "overlap" if atom["overlap"] else "content"})
            for heading in atom["heading_blocks"]:
                source_blocks.append(heading)
                reference_records.extend(heading["references"])
                source_segments.append({"block_id": heading["block_id"], "page": heading["page"], "bbox": heading["bbox"],
                                        "char_start": 0, "char_end": len(heading["text"]), "source_text": heading["text"],
                                        "row_index": None, "fragment_index": 1, "fragment_count": 1, "role": "context"})
        text = _render(group, with_context=False)
        embedding_text = _render(group)
        token_count = tokenizer.count(embedding_text)
        if token_count > max_tokens:
            raise AssertionError("Final embedding budget violated")
        source_segments = _unique(source_segments)
        is_docx = document.get("document_format") == "docx"
        if is_docx:
            blocks_by_id = {source["block_id"]: source for source in source_blocks}
            for segment in source_segments:
                segment["location"] = dict(blocks_by_id[segment["block_id"]]["location"])
                if segment.get("row_index") is not None:
                    # Actual one-based Word table row: the first row is the header.
                    segment["location"]["row"] = segment["row_index"] + 1
        chunk = {key: document.get(key) for key in ("document_id", "version_id", "sha256", "title", "filename", "revision", "effective_date", "language", "authority", "scope")}
        chunk.update({"text": text, "embedding_text": embedding_text, "token_count": token_count,
                      "max_tokens": max_tokens, "chunking_config_id": config_id, "parser_config_id": document.get("parser_config_id"),
                      "pages": sorted(set(s["page"] for s in source_segments if s["page"] is not None)), "section": block["section"],
                      "heading": block["heading"], "procedure_id": block.get("procedure_id"),
                      "procedure_heading": block.get("procedure_heading"),
                      "step_numbers": list(dict.fromkeys(a["block"]["step_number"] for a in group if a["block"].get("step_number") is not None)),
                      "table_ids": list(dict.fromkeys(a["block"]["table_id"] for a in group if a["block"].get("table_id"))),
                      "block_ids": list(dict.fromkeys(b["block_id"] for b in source_blocks)),
                      "block_kinds": list(dict.fromkeys(b["kind"] for b in source_blocks)),
                      "references": _unique(reference_records), "source_segments": source_segments,
                      "page_spans": _unique([{"page": s["page"], "bbox": s["bbox"], "block_id": s["block_id"]} for s in source_segments]),
                      "printed_page_labels": _unique([{"page": b["page"], "label": b.get("printed_page_label")} for b in source_blocks]),
                      "contains_split_unit": any(a["fragment_count"] > 1 for a in group),
                      "overlap_block_ids": list(dict.fromkeys(a["block"]["block_id"] for a in group if a["overlap"])),
                      "procedure_completeness": "not_assessed", "structural_key": list(group[0]["key"]),
                      "warnings": []})
        if document.get("ingestion_profile") == "admin":
            chunk["ingestion_profile"] = "admin"
            chunk["document_format"] = document["document_format"]
        if is_docx:
            chunk.update(document_format="docx", locations=_unique([s["location"] for s in source_segments]),
                         location_basis=document["location_basis"], page_spans=[], printed_page_labels=[])
        chunk["chunk_id"] = "chunk_" + _digest([document["version_id"], document.get("parser_config_id"), config_id, source_segments, embedding_text])
        chunks.append(chunk)

    for atom in atoms:
        if group and (group[0]["key"] != atom["key"] or tokenizer.count(_render([*group, atom])) > max_tokens):
            previous = group
            flush()
            group = []
            # Overlap is bounded and uses whole existing units, never arbitrary
            # token tails or table rows detached from their repeated headers.
            if previous[0]["key"] == atom["key"] and atom["key"][2] != "table" and overlap_tokens:
                tail = previous[-1]
                if tokenizer.count(tail["text"]) <= overlap_tokens and tokenizer.count(_render([tail, atom])) <= max_tokens:
                    group = [{**tail, "overlap": True}]
        group.append(atom)
    flush()
    for index, chunk in enumerate(chunks):
        chunk["chunk_index"] = index
        chunk["previous_chunk_id"] = chunks[index-1]["chunk_id"] if index and chunks[index-1]["structural_key"] == chunk["structural_key"] else None
        chunk["next_chunk_id"] = chunks[index+1]["chunk_id"] if index+1 < len(chunks) and chunks[index+1]["structural_key"] == chunk["structural_key"] else None
    covered = {block_id for chunk in chunks for block_id in chunk["block_ids"]}
    if covered != {block["block_id"] for block in document["blocks"]}:
        raise AssertionError("Source block coverage failed")
    event("ingestion.chunked", document_id=document["document_id"], version_id=document["version_id"], chunk_count=len(chunks), max_chunk_tokens=max((c["token_count"] for c in chunks), default=0), token_limit=max_tokens, block_coverage_complete=True)
    return chunks
