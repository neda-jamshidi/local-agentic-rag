"""Deterministic pdfplumber extraction for the reviewed, born-digital corpus.

Geometry separates tables from prose before line grouping. Header/footer text is
retained on page records but excluded from evidence blocks. Fonts distinguish
numbered section headings from numbered procedure steps. This is deliberately
not an OCR or arbitrary-layout parser: unsupported layouts emit warnings/errors.
"""
from __future__ import annotations

from local_rag.core.observability import event, log_context, observed, span

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pdfplumber

PARSER_CONFIG_ID = "pdfplumber-structure-v2:body40-790:lines3:merged-warning:glyph-coverage"
_TABLE_CAPTION = re.compile(r"^(?:Table|Tabella)\s+([\w.]+(?:-[\w]+)*)\b", re.I)
_SECTION = re.compile(r"^(\d+(?:\.\d+)*(?:-[A-Z])?)\.?\s+")
_PROCEDURE = re.compile(r"\b((?:IO|P|PROC)-[A-Za-z0-9][A-Za-z0-9_.-]*)\b")
_STEP = re.compile(r"^(\d+)\.\s+")


def _clean(text: str | None) -> str:
    """Normalize layout whitespace only; retain punctuation, units, and codes."""
    return re.sub(r"\s+", " ", text or "").strip()


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def extract_references(text: str, document_id: str) -> list[dict]:
    """Retain mentions and raw spans, without claiming dependency resolution."""
    patterns = [
        ("document", r"\[([A-Za-z][A-Za-z0-9_.-]{0,63})\]"),
        ("table", r"(?:Table|Tabella|Tab\.)\s+([A-Za-z0-9][A-Za-z0-9_.-]*)"),
        ("procedure", r"\b((?:IO|P|PROC)-[A-Za-z0-9][A-Za-z0-9_.-]*)(?![-\w])"),
        ("section", r"§\s*(\d+(?:\.\d+)*(?:-[A-Z])?)"),
        ("chapter", r"(?:chapter|capitolo|chapters)\s+(\d+(?:[.\-]\d+)*)"),
        ("step_range", r"(?:steps?|pass[io])\s+((?:da\s+)?\d+(?:\s*(?:to|a|e|-)\s*\d+)?)"),
        ("form", r"\b(MOD-[A-Z]+-\d+)\b"),
    ]
    refs = []
    for kind, pattern in patterns:
        for match in re.finditer(pattern, text, re.I):
            target = match.group(1)
            hint = None
            if kind == "document":
                hint = target.upper()
            else:
                previous = list(re.finditer(r"\[([A-Za-z][A-Za-z0-9_.-]{0,63})\]", text[max(0, match.start()-75):match.start()]))
                hint = previous[-1].group(1) if previous else document_id
            refs.append({"kind": kind, "raw": match.group(0), "target_id": target,
                         "target_document_hint": hint, "start": match.start(), "end": match.end(),
                         "resolution_status": "unresolved", "hint_is_not_resolution": True})
    return sorted(refs, key=lambda r: (r["start"], r["end"], r["kind"]))


def _bbox(lines: list[dict]) -> list[float]:
    return [round(min(l["x0"] for l in lines), 4), round(min(l["top"] for l in lines), 4),
            round(max(l["x1"] for l in lines), 4), round(max(l["bottom"] for l in lines), 4)]


def _heading(line: dict) -> bool:
    chars = [c for c in line["chars"] if c["text"].strip()]
    return bool(chars and min(c["size"] for c in chars) >= 10
                and sum("Bold" in c["fontname"] for c in chars)/len(chars) > 0.9)


def _inside(line: dict, box: tuple) -> bool:
    cx, cy = (line["x0"]+line["x1"])/2, (line["top"]+line["bottom"])/2
    return box[0]-1 <= cx <= box[2]+1 and box[1]-1 <= cy <= box[3]+1


def _page_units(page, *, include_margins: bool = False) -> tuple[list[dict], dict]:
    tables = sorted(page.find_tables(), key=lambda t: (t.bbox[1], t.bbox[0]))
    lines = page.extract_text_lines(layout=False, return_chars=True)
    top, bottom = (0, page.height) if include_margins else (40, min(790, page.height-45))
    body = [line for line in lines if top <= line["top"] and line["bottom"] <= bottom]
    prose = [line for line in body if not any(_inside(line, table.bbox) for table in tables)]
    units: list[dict] = []
    pending: list[dict] = []
    kind = "text"

    def flush() -> None:
        nonlocal pending
        if pending:
            units.append({"kind": kind, "text": _clean(" ".join(l["text"] for l in pending)),
                          "bbox": _bbox(pending), "font_size": max(c["size"] for l in pending for c in l["chars"])})
            pending = []

    for line in prose:
        is_heading = _heading(line)
        line_kind = "heading" if is_heading else "procedure_step" if _STEP.match(line["text"]) else "text"
        starts_new_step = line_kind == "procedure_step"
        heading_continuation = (is_heading and kind == "heading" and pending
                                and not _SECTION.match(line["text"]) and not _PROCEDURE.match(line["text"])
                                and not _TABLE_CAPTION.match(line["text"])
                                and line["top"]-pending[-1]["bottom"] <= 5
                                and abs(line["chars"][0]["size"]-pending[-1]["chars"][0]["size"]) < 0.1)
        continuation = (pending and not starts_new_step and not is_heading and kind != "heading"
                        and line["top"]-pending[-1]["bottom"] <= 5)
        if pending and not (heading_continuation or continuation):
            flush()
        if not pending:
            kind = line_kind
        pending.append(line)
    flush()
    table_warnings = []
    for table in tables:
        raw = table.extract()
        if not raw or len(raw) < 2:
            table_warnings.append("Table with no header/data rows requires review")
            continue
        headers = [_clean(cell) for cell in raw[0]]
        rows, row_boxes, merged_notes = [], [], []
        for idx, row in enumerate(raw[1:], 1):
            cells = [_clean(cell) for cell in row]
            nonempty = [cell for cell in cells if cell]
            if len(nonempty) == 1 and re.match(r"^(WARNING|DANGER|ATTENZIONE|PERICOLO)\b", nonempty[0]):
                note = {"kind": "text", "text": nonempty[0], "bbox": list(table.rows[idx].bbox),
                        "is_warning": True, "extraction_note": "Full-width warning separated from adjacent table"}
                units.append(note)
                merged_notes.append(nonempty[0])
            else:
                if len(cells) != len(headers) or not nonempty:
                    table_warnings.append("Empty/ragged table row requires review")
                rows.append(cells)
                row_boxes.append(list(table.rows[idx].bbox))
        units.append({"kind": "table", "text": "\n".join([" | ".join(headers), *(" | ".join(row) for row in rows)]),
                      "bbox": list(table.bbox), "headers": headers, "rows": rows,
                      "row_bboxes": row_boxes, "raw_rows": raw, "separated_warnings": merged_notes})
    units.sort(key=lambda u: (u["bbox"][1], u["bbox"][0]))
    raw_text = page.extract_text(layout=False) or ""
    label_match = re.search(r"(?:Page|Pag\.)\s+(\d+)\b", " ".join(l["text"] for l in lines if l["top"] > 790))
    info = {"page": page.page_number, "width": page.width, "height": page.height,
            "printed_page_label": label_match.group(1) if label_match else None,
            "raw_text": raw_text, "character_count": len(page.chars),
            "excluded_header_footer": [l["text"] for l in lines if l not in body],
            "table_segments": len(tables), "warnings": table_warnings}
    source_body = Counter(c["text"] for c in page.chars if c["text"].strip()
                          and c["top"] >= top and c["bottom"] <= bottom)
    represented = Counter(c for unit in units for c in unit["text"] if not c.isspace())
    missing = source_body-represented
    info["body_glyph_coverage"] = {"source_nonwhitespace_glyphs": sum(source_body.values()),
                                    "missing_glyph_counts": dict(missing), "passed": not bool(missing),
                                    "limitation": "Glyph multiset coverage detects missing characters, not reading order or semantic association."}
    if missing:
        info["warnings"].append("Some body glyphs are not represented in extraction blocks; review required")
    if not page.chars or not raw_text.strip():
        info["warnings"].append("Page has no extractable text; OCR is not implemented")
    if "\ufffd" in raw_text or "\x00" in raw_text:
        info["warnings"].append("Replacement or NUL characters require review")
    return units, info


def extract_document(pdf_path: Path, metadata: dict) -> dict:
    """Extract with source-name privacy retained throughout its diagnostic span."""
    with log_context(sensitive_values=(str(pdf_path), Path(pdf_path).name, metadata.get("title", ""))):
        with span("ingestion.extract_pdf"):
            return _extract_document(pdf_path, metadata)


def _extract_document(pdf_path: Path, metadata: dict) -> dict:
    """Extract an immutable source version; never write to the source PDF."""
    pdf_path = Path(pdf_path)
    if pdf_path.suffix.lower() == ".docx" or metadata.get("ingestion_profile") == "admin":
        from .uploaded import extract_uploaded_document
        return extract_uploaded_document(pdf_path, metadata)
    source = pdf_path.read_bytes()
    sha = hashlib.sha256(source).hexdigest()
    if metadata.get("expected_sha256") and metadata["expected_sha256"] != sha:
        raise ValueError(f"Source hash differs from reviewed manifest: {pdf_path.name}")
    doc_id = metadata["document_id"]
    version_id = f"{doc_id}:{sha}"
    doc = {key: metadata.get(key) for key in ("document_id", "title", "language", "revision", "effective_date", "authority", "scope", "supersedes_version_id")}
    doc.update({"version_id": version_id, "sha256": sha, "filename": pdf_path.name,
                "source_bytes": len(source), "metadata": dict(metadata), "parser_config_id": PARSER_CONFIG_ID,
                "pages": [], "blocks": [], "warnings": [], "ingestion_status": "extracted"})
    state = {"section": "front_matter", "heading": metadata["title"], "procedure_id": None,
             "procedure_heading": None, "table_caption": None, "last_table": None}
    with pdfplumber.open(pdf_path) as pdf:
        doc["pdf_metadata"] = {str(k): str(v) for k,v in pdf.metadata.items()}
        doc["page_count"] = len(pdf.pages)
        if metadata.get("expected_pages") and len(pdf.pages) != metadata["expected_pages"]:
            raise ValueError(f"Page count differs from reviewed manifest: {pdf_path.name}")
        for page in pdf.pages:
            units, page_info = _page_units(page)
            doc["pages"].append(page_info)
            doc["warnings"].extend({"page": page.page_number, "message": warning} for warning in page_info["warnings"])
            for unit in units:
                text, kind = unit["text"], unit["kind"]
                if kind == "heading":
                    caption = _TABLE_CAPTION.match(text)
                    if caption:
                        state["table_caption"] = {"id": caption.group(1), "text": text}
                    elif text.lower() in {"procedura", "procedure"}:
                        state["table_caption"] = None
                        if state["procedure_id"]:
                            state["section"] = state["procedure_id"]
                            state["heading"] = state["procedure_heading"] or text
                    else:
                        state["table_caption"] = None
                        section = _SECTION.match(text)
                        proc = _PROCEDURE.search(text)
                        if proc:
                            state["procedure_id"] = proc.group(1)
                            state["procedure_heading"] = text
                        elif section:
                            state["procedure_id"] = None
                            state["procedure_heading"] = text if state["procedure_id"] else None
                        elif text.startswith("Allegato "):
                            state["procedure_id"] = None
                            state["procedure_heading"] = None
                        state["section"] = section.group(1) if section else proc.group(1) if proc else "Allegato A" if text.startswith("Allegato A") else "front_matter"
                        state["heading"] = text
                block = dict(unit)
                block.update({"page": page.page_number, "printed_page_label": page_info["printed_page_label"],
                              "section": state["section"], "heading": state["heading"],
                              "procedure_id": state["procedure_id"], "procedure_heading": state["procedure_heading"],
                              "step_number": int(_STEP.match(text).group(1)) if kind == "procedure_step" else None})
                if kind == "table":
                    last = state["last_table"]
                    caption = state["table_caption"]
                    continued = bool(not caption and last and last["page"] == page.page_number-1
                                     and last["headers"] == block["headers"] and last["parent_section"] == state["section"])
                    table_id = caption["id"] if caption else last["table_id"] if continued else state["section"]
                    # An explicit preceding prose reference identifies uncaptioned tables.
                    if not caption and not continued and doc["blocks"]:
                        refs = re.findall(r"Table\s+(7\.\d+-[A-Z])", doc["blocks"][-1]["text"])
                        if refs and state["section"] == refs[-1].split("-")[0]:
                            table_id = refs[-1]
                    block.update({"table_id": table_id, "parent_section": state["section"], "section": table_id,
                                  "heading": caption["text"] if caption else last["heading"] if continued else state["heading"],
                                  "continued_from_page": last["page"] if continued else None,
                                  "table_segment_index": last.get("table_segment_index", 1)+1 if continued else 1})
                    state["last_table"] = block
                    state["table_caption"] = None
                if kind == "heading" and _TABLE_CAPTION.match(text):
                    block["section"] = _TABLE_CAPTION.match(text).group(1)
                    block["heading"] = text
                block["block_id"] = f"{doc_id}:b:{_hash([version_id,PARSER_CONFIG_ID,len(doc['blocks']),page.page_number,text,block['bbox']])[:24]}"
                block["references"] = extract_references(text, doc_id)
                for reference in block["references"]:
                    reference.update({"source_block_id": block["block_id"], "source_version_id": version_id, "source_page": page.page_number})
                doc["blocks"].append(block)
    first_text = doc["pages"][0]["raw_text"] if doc["pages"] else ""
    revision = re.search(r"(?:Revision(?:e)?|Rev\.)\s*(\d+(?:\.\d+)*)", first_text)
    doc["observed_revision"] = revision.group(1) if revision else None
    if not revision or revision.group(1) != str(metadata["revision"]):
        raise ValueError("Visible document revision does not match reviewed metadata")
    italian_date = re.search(r"(?:del\s+)(\d{2})/(\d{2})/(\d{4})", first_text)
    english_date = re.search(r"\((January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})\)", first_text)
    if italian_date:
        day, month, year = italian_date.groups()
        doc["observed_effective_date"] = f"{year}-{month}-{day}"
    elif english_date:
        month_name, year = english_date.groups()
        months = "January February March April May June July August September October November December".split()
        doc["observed_effective_date"] = f"{year}-{months.index(month_name)+1:02d}"
    else:
        doc["observed_effective_date"] = None
    if metadata.get("effective_date") and doc["observed_effective_date"] != metadata["effective_date"]:
        raise ValueError("Visible document revision date does not match reviewed metadata")
    code = metadata.get("document_code")
    doc["observed_document_code"] = code if code and code in first_text else None
    if code and doc["observed_document_code"] is None:
        raise ValueError("Document code is absent from the visible first-page declaration")
    if any(not page["character_count"] for page in doc["pages"]):
        doc["ingestion_status"] = "needs_review"
    if doc["warnings"]:
        doc["ingestion_status"] = "needs_review"
    # This check documents and protects the read-only source boundary.
    if hashlib.sha256(pdf_path.read_bytes()).hexdigest() != sha:
        raise RuntimeError("PDF bytes changed during extraction")
    event("ingestion.extracted", document_id=doc["document_id"], version_id=doc["version_id"], source_sha256=doc["sha256"], pages=len(doc["pages"]), blocks=len(doc["blocks"]), tables=sum(b["kind"] == "table" for b in doc["blocks"]), warning_count=len(doc["warnings"]), status=doc["ingestion_status"])
    return doc
