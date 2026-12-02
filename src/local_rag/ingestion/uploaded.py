"""Bounded source adapters for customer uploads, feeding the existing chunker.

No Office/LibreOffice execution, OCR, network fetching, inferred corpus authority,
or invented Word pagination. DOCX references identify body paragraphs/tables in
their immutable source version. Unsupported text-bearing structures fail closed.
"""
from __future__ import annotations

from local_rag.core.observability import event, log_context, span

import hashlib
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
import xml.etree.ElementTree as ET
import zipfile

from .extract import _hash, _page_units

MAX_SOURCE_BYTES = 10 * 1024 * 1024
MAX_EXTRACTED_CHARS = 300_000
MAX_PDF_PAGES = 100
MAX_DOCX_EXPANDED_BYTES = 30 * 1024 * 1024
PDF_PARSER_ID = "pdfplumber-admin-v1:full-page:unresolved-references"
DOCX_PARSER_ID = "ooxml-admin-v1:body-locations:explicit-numbering"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_NUMBERED = re.compile(r"^(\d+)[.)]\s+")


def _references(text, document_id):
    """Record generic mentions; procedure identifiers do not establish ownership."""
    patterns = [("document", r"\[([A-Za-z][A-Za-z0-9_.-]{0,63})\]"),
                ("procedure", r"\b((?:P|IO|PROC)-[A-Za-z0-9][A-Za-z0-9_.-]*)\b"),
                ("section", r"(?:§\s*|(?:section|sezione)\s+)(\d+(?:\.\d+)*(?:-[A-Z])?)"),
                ("table", r"(?:Table|Tabella)\s+([A-Za-z0-9][A-Za-z0-9_.-]*)"),
                ("form", r"\b(MOD-[A-Z]+-\d+)\b")]
    result = []
    for kind, pattern in patterns:
        for match in re.finditer(pattern, text, re.I):
            result.append({"kind": kind, "raw": match.group(0), "target_id": match.group(1),
                           "target_document_hint": None, "start": match.start(), "end": match.end(),
                           "resolution_status": "unresolved", "hint_is_not_resolution": True,
                           "admin_reference": True})
    return sorted(result, key=lambda row: (row["start"], row["end"], row["kind"]))


def _document(path, metadata, content, format_name):
    sha = hashlib.sha256(content).hexdigest()
    if metadata.get("expected_sha256") and metadata["expected_sha256"] != sha:
        raise ValueError("Source hash differs from upload metadata")
    result = {key: metadata.get(key) for key in ("document_id", "title", "language", "revision", "effective_date",
                                               "authority", "scope", "supersedes_version_id")}
    result.update(version_id=f"{metadata['document_id']}:{sha}", sha256=sha,
                  filename=metadata.get("filename", path.name), document_format=format_name,
                  source_bytes=len(content), metadata={**metadata, "ingestion_profile": "admin", "document_format": format_name},
                  ingestion_profile="admin", parser_config_id=DOCX_PARSER_ID if format_name == "docx" else PDF_PARSER_ID,
                  pages=[], page_count=None, blocks=[], warnings=[], ingestion_status="extracted",
                  revision_declaration="administrator", observed_revision=None)
    return result


def _add_block(doc, unit, *, section, heading, procedure_id=None, location=None):
    doc["extracted_character_count"] = doc.get("extracted_character_count", 0) + len(unit["text"])
    if doc["extracted_character_count"] > MAX_EXTRACTED_CHARS:
        raise ValueError("Extracted text exceeds the 300000-character prototype limit")
    block = {"printed_page_label": None, "procedure_heading": heading if procedure_id else None,
             "step_number": None, **unit, "section": section, "heading": heading,
             "procedure_id": procedure_id}
    if location is not None:
        block["location"] = location
    if unit["kind"] == "procedure_step":
        match = _NUMBERED.match(unit["text"])
        block["step_number"] = unit.get("step_number") or (int(match.group(1)) if match else None)
    block["block_id"] = f"{doc['document_id']}:b:{_hash([doc['version_id'],doc['parser_config_id'],len(doc['blocks']),unit])[:24]}"
    block["references"] = _references(unit["text"], doc["document_id"])
    for reference in block["references"]:
        reference.update(source_block_id=block["block_id"], source_version_id=doc["version_id"], source_page=unit["page"])
        if location is not None:
            reference["source_location"] = dict(location)
    doc["blocks"].append(block)


def _finish(doc):
    length = sum(len(block["text"]) for block in doc["blocks"])
    if length > MAX_EXTRACTED_CHARS:
        raise ValueError("Extracted text exceeds the 300000-character prototype limit")
    if not doc["blocks"] or not any(block["text"].strip() for block in doc["blocks"]):
        raise ValueError("The document contains no extractable text; OCR is not implemented")
    initial_text = "\n".join(block["text"] for block in doc["blocks"][:12])
    revision = re.search(r"(?:Revision(?:e)?|Rev\.)\s*([A-Za-z0-9][A-Za-z0-9_.-]*)", initial_text, re.I)
    if revision:
        doc["observed_revision"] = revision.group(1).rstrip(".")
        if doc["observed_revision"].casefold() != str(doc["revision"]).casefold():
            doc["warnings"].append({"message": "Visible document revision conflicts with administrator metadata"})
    if doc["warnings"]:
        doc["ingestion_status"] = "needs_review"
    return doc


def _pdf(path, metadata, content):
    import pdfplumber
    if not content.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a PDF")
    doc = _document(path, metadata, content, "pdf")
    section, heading, procedure = "front_matter", metadata["title"], None
    with pdfplumber.open(BytesIO(content)) as pdf:
        if len(pdf.pages) > MAX_PDF_PAGES:
            raise ValueError("PDF exceeds the 100-page prototype limit")
        doc["page_count"] = len(pdf.pages)
        for page in pdf.pages:
            units, info = _page_units(page, include_margins=True)
            doc["pages"].append(info)
            doc["warnings"].extend({"page": page.page_number, "message": value} for value in info["warnings"])
            for unit in units:
                text = unit["text"]
                if unit["kind"] == "heading":
                    section, heading = text, text
                    proc = re.search(r"\b((?:P|IO|PROC)-[A-Za-z0-9][A-Za-z0-9_.-]*)\b", text)
                    procedure = proc.group(1) if proc else None
                if unit["kind"] == "table":
                    unit["table_id"] = f"table-{page.page_number}-{sum(b['kind']=='table' for b in doc['blocks'])+1}"
                _add_block(doc, {**unit, "page": page.page_number}, section=section,
                           heading=heading, procedure_id=procedure)
    return _finish(doc)


def _xml(data):
    if b"\x00" in data:
        raise ValueError("DOCX XML must use UTF-8-compatible encoding; NUL/UTF-16 content requires review")
    if b"<!DOCTYPE" in data.upper() or b"<!ENTITY" in data.upper():
        raise ValueError("DTD and entity declarations are not supported in DOCX")
    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError("Malformed DOCX XML") from exc


def _package(content):
    try:
        archive = zipfile.ZipFile(BytesIO(content))
    except zipfile.BadZipFile as exc:
        raise ValueError("The uploaded file is not a DOCX package") from exc
    with archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(infos) > 2000 or len(set(names)) != len(names):
            raise ValueError("Duplicate or excessive DOCX package entries")
        if sum(info.file_size for info in infos) > MAX_DOCX_EXPANDED_BYTES:
            raise ValueError("DOCX expanded size exceeds 30 MiB")
        parts = {}
        for info in infos:
            path = PurePosixPath(info.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in info.filename or info.flag_bits & 1:
                raise ValueError("Unsafe or encrypted DOCX package entry")
            if info.file_size > 10 * 1024 * 1024 or (info.file_size > 1_000_000 and info.file_size > 200 * max(1, info.compress_size)):
                raise ValueError("DOCX package entry exceeds extraction limits")
            if "vbaproject" in info.filename.lower() or info.filename.startswith("word/embeddings/"):
                raise ValueError("Macros and embedded executable objects are unsupported")
            if info.is_dir():
                continue
            # Read only bounded metadata/XML; embedded binary images are never executed.
            if info.filename.endswith((".xml", ".rels")):
                parts[info.filename] = _xml(archive.read(info))
        if "[Content_Types].xml" not in parts or "word/document.xml" not in parts:
            raise ValueError("Required DOCX package parts are missing")
        types = parts["[Content_Types].xml"]
        declared = [element.get("ContentType", "") for element in types if element.get("PartName") == "/word/document.xml"]
        if declared != ["application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"]:
            raise ValueError("Only ordinary DOCX document content is supported")
        for name, tree in parts.items():
            if name.endswith(".rels") and any(item.get("TargetMode", "").lower() == "external" for item in tree):
                raise ValueError("DOCX external relationships are unsupported; no content is fetched")
        return parts


def _paragraph_text(paragraph):
    text = []
    for item in paragraph.iter():
        if item.tag == W + "t":
            text.append(item.text or "")
        elif item.tag == W + "tab":
            text.append("\t")
        elif item.tag in {W + "br", W + "cr"}:
            text.append("\n")
        elif item.tag == W + "noBreakHyphen":
            text.append("\u2011")
        elif item.tag == W + "softHyphen":
            text.append("\u00ad")
    return "".join(text).strip()


def _val(element, child, default=None):
    found = element.find(W + child) if element is not None else None
    return found.get(W + "val", default) if found is not None else default


class _Numbering:
    def __init__(self, parts):
        self.definitions, self.instances, self.counts = {}, {}, {}
        root = parts.get("word/numbering.xml")
        if root is not None:
            for item in root.findall(W + "abstractNum"):
                self.definitions[item.get(W + "abstractNumId")] = {
                    int(level.get(W + "ilvl", "0")): {"format": _val(level, "numFmt"), "text": _val(level, "lvlText"),
                                                     "start": int(_val(level, "start", "1"))}
                    for level in item.findall(W + "lvl")}
            for item in root.findall(W + "num"):
                levels = {level: dict(value) for level, value in self.definitions.get(_val(item, "abstractNumId"), {}).items()}
                for override in item.findall(W + "lvlOverride"):
                    if override.find(W + "lvl") is not None:
                        raise ValueError("DOCX custom numbering-level overrides require review")
                    level = int(override.get(W + "ilvl", "0"))
                    if level in levels and _val(override, "startOverride") is not None:
                        levels[level]["start"] = int(_val(override, "startOverride"))
                self.instances[item.get(W + "numId")] = levels

    def prefix(self, properties):
        num_id, level = _val(properties, "numId"), int(_val(properties, "ilvl", "0"))
        if num_id == "0":
            return "", None
        levels = self.instances.get(num_id, {})
        spec = levels.get(level)
        if not spec or spec["format"] not in {"decimal", "bullet"} or not spec["text"]:
            raise ValueError("DOCX uses unresolved or unsupported automatic numbering")
        counts = self.counts.setdefault(num_id, {})
        counts[level] = counts.get(level, spec["start"] - 1) + 1
        for child in list(counts):
            if child > level:
                del counts[child]
        prefix = spec["text"]
        for other in range(9):
            if f"%{other+1}" in prefix:
                parent = levels.get(other)
                if parent is None or parent["format"] != "decimal":
                    raise ValueError("DOCX numbering references an unsupported level")
                prefix = prefix.replace(f"%{other+1}", str(counts.get(other, parent["start"])))
        return prefix + " ", counts[level] if spec["format"] == "decimal" else None


def _docx(path, metadata, content):
    parts = _package(content)
    doc = _document(path, metadata, content, "docx")
    doc["location_basis"] = "One-based body paragraph/table order, including empty paragraphs; table row 1 is the header. Physical pages are unavailable."
    root = parts["word/document.xml"]
    body = root.find(W + "body")
    if body is None:
        raise ValueError("DOCX main body is missing")
    unsupported = {"drawing", "pict", "object", "altChunk", "txbxContent", "ins", "del", "moveFrom", "moveTo", "fldChar", "fldSimple", "sdt", "sym"}
    if any(item.tag in {W + name for name in unsupported} for item in body.iter()):
        raise ValueError("DOCX contains unsupported images, fields, controls, tracked edits or embedded content; review a plain-text export")
    for name, tree in parts.items():
        if name.startswith(("word/header", "word/footer", "word/footnotes", "word/endnotes")) and any(item.text and item.text.strip() for item in tree.iter(W + "t")):
            raise ValueError("DOCX header/footer/footnote text requires review; it is not silently omitted")
    styles = {}
    style_root = parts.get("word/styles.xml")
    if style_root is not None:
        styles = {item.get(W + "styleId"): item for item in style_root.findall(W + "style")}
    default_style = next((name for name, item in styles.items() if item.get(W + "type") == "paragraph"
                          and item.get(W + "default") == "1"), "")
    numbering = _Numbering(parts)

    def style_chain(style_id):
        chain, seen = [], set()
        while style_id in styles:
            if style_id in seen or len(chain) >= 20:
                raise ValueError("DOCX style inheritance is cyclic or excessive")
            seen.add(style_id)
            item = styles[style_id]
            chain.append(item)
            style_id = _val(item, "basedOn")
        return chain

    def paragraph_content(item):
        text = _paragraph_text(item)
        props = item.find(W + "pPr")
        style_id = _val(props, "pStyle", default_style)
        chain = style_chain(style_id)
        style_names = [style_id] + [_val(style, "name", "") for style in chain]
        num = props.find(W + "numPr") if props is not None else None
        if num is None:
            num = next((found for style in chain if (found := style.find(W + "pPr/" + W + "numPr")) is not None), None)
        step = None
        if num is not None:
            prefix, step = numbering.prefix(num)
            text = prefix + text
        is_heading = (any(re.match(r"^(?:heading|titolo|titre)[ _-]*\d+$", name, re.I) for name in style_names)
                      or _val(props, "outlineLvl") is not None
                      or any(style.find(W + "pPr/" + W + "outlineLvl") is not None for style in chain))
        return text, step, is_heading

    section, heading, procedure = "front_matter", metadata["title"], None
    paragraph_index = table_index = 0
    for item in body:
        if item.tag == W + "p":
            paragraph_index += 1
            text, step, is_heading = paragraph_content(item)
            if not text:
                continue
            kind = "heading" if is_heading else "procedure_step" if step is not None or _NUMBERED.match(text) else "text"
            if is_heading:
                section, heading = text, text
                match = re.search(r"\b((?:P|IO|PROC)-[A-Za-z0-9][A-Za-z0-9_.-]*)\b", text)
                procedure = match.group(1) if match else None
            location = {"kind": "paragraph", "paragraph": paragraph_index, "section": section}
            _add_block(doc, {"kind": kind, "text": text, "page": None, "bbox": None, "step_number": step},
                       section=section, heading=heading, procedure_id=procedure, location=location)
        elif item.tag == W + "tbl":
            table_index += 1
            if item.find(".//" + W + "tbl") is not None or item.find(".//" + W + "gridSpan") is not None or item.find(".//" + W + "vMerge") is not None:
                raise ValueError("DOCX merged or nested tables require review")
            rows = [["\n".join(paragraph_content(p)[0] for p in cell.findall(W + "p")) for cell in row.findall(W + "tc")]
                    for row in item.findall(W + "tr")]
            if len(rows) < 2 or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
                raise ValueError("DOCX table requires an explicit first header row and regular data rows")
            unit = {"kind": "table", "text": "\n".join(" | ".join(row) for row in rows),
                    "page": None, "bbox": None, "headers": rows[0], "rows": rows[1:],
                    "row_bboxes": [None] * (len(rows)-1), "table_id": f"table-{table_index}"}
            _add_block(doc, unit, section=section, heading=heading, procedure_id=procedure,
                       location={"kind": "table", "table": table_index, "section": section})
        elif item.tag != W + "sectPr":
            raise ValueError("DOCX contains an unsupported body structure; no content was omitted")
    return _finish(doc)


def extract_uploaded_document(path: Path, metadata: dict) -> dict:
    with log_context(sensitive_values=(str(path), Path(path).name, metadata.get("title", ""))):
        with span("ingestion.extract_upload"):
            return _extract_uploaded_document(path, metadata)


def _extract_uploaded_document(path: Path, metadata: dict) -> dict:
    path = Path(path)
    if path.stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError("Uploaded source exceeds the 10 MiB prototype limit")
    content = path.read_bytes()
    suffix = path.suffix.lower()
    if suffix not in {".pdf", ".docx"}:
        raise ValueError("Only PDF and DOCX documents are supported")
    result = (_pdf if suffix == ".pdf" else _docx)(path, metadata, content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != result["sha256"]:
        raise RuntimeError("Source bytes changed during extraction")
    event("ingestion.upload_extracted", document_id=result["document_id"], version_id=result["version_id"], source_sha256=result["sha256"], source_format=suffix[1:], blocks=len(result["blocks"]), warning_count=len(result["warnings"]))
    return result
