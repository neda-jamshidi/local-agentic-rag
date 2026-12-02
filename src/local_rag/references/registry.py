"""Read reviewed structural units from the exact extraction pinned by a snapshot."""
from __future__ import annotations

import hashlib
import copy
import json
from pathlib import Path

from local_rag.storage.registry import Registry


def matches(block: dict, selector: dict) -> bool:
    if selector.get("block_ids") and block.get("block_id") not in selector["block_ids"]:
        return False
    for key in ("section", "procedure_id", "table_id", "kind"):
        if key in selector and block.get(key) != selector[key]:
            return False
    if selector.get("kinds") and block["kind"] not in selector["kinds"]:
        return False
    if selector.get("step_numbers") and block.get("step_number") not in selector["step_numbers"]:
        return False
    return True


class StructuralRegistry:
    def __init__(self, root: Path, snapshot, *, definition: dict | None = None):
        self.root = Path(root)
        self.snapshot = snapshot
        self.definition = copy.deepcopy(definition or json.loads((self.root / "config/references.json").read_text()))
        self.reviewed_versions = self.definition["reviewed_versions"]
        self.unreviewed_documents = set()
        for alias, version in snapshot.generation["versions"].items():
            if self.reviewed_versions.get(alias) == version:
                continue
            document = snapshot.documents[version]
            if (document.get("metadata") or {}).get("ingestion_profile") != "admin":
                raise ValueError("Reviewed reference registry does not match the pinned document versions; review new versions before expansion")
            self.unreviewed_documents.add(alias)
        # A changed reviewed definition remains an error. Only explicitly
        # managed uploads may extend/replace source families; they do not inherit
        # any reviewed relationships from the former source version.
        if set(self.reviewed_versions) - set(snapshot.generation["versions"]):
            raise ValueError("Reviewed reference registry does not match the pinned document versions; review new versions before expansion")
        self.reviewed_documents = set(snapshot.generation["versions"]) - self.unreviewed_documents
        self.units = self.definition["units"]
        for unit in self.units.values():
            if unit.get("document_id") in self.unreviewed_documents:
                unit.update(available=False, reason="The reviewed source version has been superseded; dependency and authority review is required")
        self.edges = [edge for edge in self.definition["edges"]
                      if self.units.get(edge["from"], {}).get("available") is not False
                      and (not edge.get("basis") or self.units.get(edge["basis"]["unit"], {}).get("available") is not False)]
        self.definition["edges"] = self.edges
        self.documents = {}
        registry = Registry(self.root / "data/sqlite/registry.sqlite3")
        for alias, version in snapshot.generation["versions"].items():
            expected_ids = {bid for c in snapshot.chunks if c["document_id"] == alias for bid in c["block_ids"]}
            candidates = [d for d in registry.get_extractions(version)
                          if {b["block_id"] for b in d.get("blocks", [])} == expected_ids]
            if len(candidates) != 1:
                raise ValueError(f"Cannot uniquely resolve the generation-pinned extraction for {alias}")
            self.documents[alias] = {**snapshot.documents[version], **candidates[0]}
        self.upload_units = {}
        for alias in sorted(self.unreviewed_documents):
            for block in self.documents[alias]["blocks"]:
                identifier = f"{alias}:upload:{block['block_id']}"
                self.units[identifier] = {"document_id": alias, "selector": {"block_ids": [block["block_id"]]},
                                          "review_status": "unreviewed_upload"}
                self.upload_units[block["block_id"]] = identifier
        self.block_to_chunks = {}
        self.block_row_to_chunks = {}
        for chunk in snapshot.chunks:
            for block_id in chunk["block_ids"]:
                self.block_to_chunks.setdefault(block_id, []).append(chunk["chunk_id"])
            for segment in chunk["source_segments"]:
                if segment.get("row_index") is not None and segment.get("role") == "content":
                    key = (segment["block_id"], segment["row_index"])
                    ids = self.block_row_to_chunks.setdefault(key, [])
                    if chunk["chunk_id"] not in ids:
                        ids.append(chunk["chunk_id"])
        # A reviewed graph must actually resolve against the pinned corpus.
        # External references are explicit unavailable units, not empty selectors.
        for unit_id, unit in self.units.items():
            if unit.get("available") is not False and not self.resolve_unit(unit_id):
                raise ValueError(f"Reviewed structural selector resolves no source evidence: {unit_id}")
        for edge in self.edges:
            if edge["from"] not in self.units:
                raise ValueError(f"Reviewed edge has no source unit: {edge['edge_id']}")
            source = [b for b in self.resolve_unit(edge["from"])
                      if not edge.get("source_selector") or matches(b, edge["source_selector"])]
            if not source:
                raise ValueError(f"Reviewed edge lacks source provenance: {edge['edge_id']}")
            if edge.get("basis"):
                basis = edge["basis"]
                governing = [b for b in self.resolve_unit(basis["unit"])
                             if not basis.get("selector") or matches(b, basis["selector"])]
                if not governing:
                    raise ValueError(f"Reviewed applicability edge lacks governing source provenance: {edge['edge_id']}")

    def resolve_unit(self, unit_id: str) -> list[dict]:
        unit = self.units.get(unit_id)
        if not unit or unit.get("available") is False:
            return []
        blocks = [dict(b) for b in self.documents[unit["document_id"]]["blocks"] if matches(b, unit["selector"])]
        row_key = unit["selector"].get("row_key")
        if row_key:
            rows = []
            for block in blocks:
                for index, values in enumerate(block.get("rows", [])):
                    if values and values[0] == row_key:
                        rows.append({**block, "selected_row_index": index, "selected_row": values})
            return rows
        return blocks

    def evidence_for_block(self, unit_id: str, block: dict) -> dict:
        alias = self.units[unit_id]["document_id"]
        document = self.documents[alias]
        text = block["text"]
        row_index = block.get("selected_row_index")
        segments = []
        if row_index is not None:
            header = " | ".join(block["headers"])
            row_text = " | ".join(block["selected_row"])
            text = header + "\n" + row_text
            for part, row in ((header, None), (row_text, row_index + 1)):
                start = block["text"].find(part)
                if start < 0:
                    raise ValueError("Selected table evidence is not an exact source span")
                segments.append({"block_id": block["block_id"], "page": block["page"],
                                 "bbox": block["bbox"] if row is None else block["row_bboxes"][row_index],
                                 "char_start": start, "char_end": start + len(part), "source_text": part,
                                 "row_index": row, "role": "content"})
        else:
            segments.append({"block_id": block["block_id"], "page": block["page"], "bbox": block["bbox"],
                             "char_start": 0, "char_end": len(text), "source_text": text,
                             "row_index": None, "role": "content"})
        if block.get("location"):
            for segment in segments:
                segment["location"] = copy.deepcopy(block["location"])
                if segment.get("row_index") is not None:
                    segment["location"]["row"] = segment["row_index"] + 1
        identity = json.dumps([self.snapshot.generation_id, document["version_id"], block["block_id"], row_index], separators=(",", ":"))
        evidence_id = "E_" + hashlib.sha256(identity.encode()).hexdigest()[:16]
        source_chunk_ids = (self.block_to_chunks.get(block["block_id"], []) if row_index is None
                            else self.block_row_to_chunks.get((block["block_id"], row_index + 1), []))
        if not source_chunk_ids:
            raise ValueError("Canonical evidence has no matching source chunk for its block/row")
        result = {"evidence_id": evidence_id, "text": text, "embedding_text": text,
                "generation_id": self.snapshot.generation_id,
                "document_id": alias, "version_id": document["version_id"], "sha256": document["sha256"],
                "filename": document["filename"], "title": document["title"], "document_title": document["title"],
                "revision": document["revision"], "effective_date": document.get("effective_date"),
                "language": document["language"], "authority": document["authority"], "scope": document["scope"],
                "source_path": document["source_path"], "pages": [block["page"]] if block["page"] is not None else [],
                "page_spans": [{"page": block["page"], "bbox": segment["bbox"], "block_id": block["block_id"]} for segment in segments] if block["page"] is not None else [],
                "source_segments": segments, "block_ids": [block["block_id"]], "block_kind": block["kind"],
                "source_chunk_ids": source_chunk_ids,
                "section": block["section"], "heading": block.get("heading"), "procedure_id": block.get("procedure_id"),
                "step_numbers": [block["step_number"]] if block.get("step_number") is not None else [],
                "table_ids": [block["table_id"]] if block.get("table_id") else [],
                "references": block.get("references", []), "unit_ids": [unit_id],
                "mandatory": True, "priority": "safety" if self.units[unit_id].get("safety") else "dependency"}
        if document.get("document_format") == "docx" or (document.get("metadata") or {}).get("document_format") == "docx":
            result["document_format"] = "docx"
            result["locations"] = [copy.deepcopy(segment["location"]) for segment in segments]
        if alias in self.unreviewed_documents:
            result["authority_review_status"] = "unreviewed_upload"
        return result

    def source_evidence_ids(self, unit_id: str, selector: dict | None = None) -> list[str]:
        return [self.evidence_for_block(unit_id, block)["evidence_id"]
                for block in self.resolve_unit(unit_id) if selector is None or matches(block, selector)]

    def context_views(self, evidence: dict) -> list[dict]:
        """Split a canonical full table into complete, exact row views.

        The unchanged parent remains in the expanded evidence set. Row views
        expose the activity/component label beside its values to generation,
        without using the question to select or rewrite any row. Existing
        selected-alarm rows and non-table blocks retain their canonical IDs.
        """
        if evidence["block_kind"] != "table" or any(s.get("row_index") is not None for s in evidence["source_segments"]):
            return [dict(evidence)]
        source = next(b for b in self.documents[evidence["document_id"]]["blocks"]
                      if b["block_id"] == evidence["block_ids"][0])
        views = []
        for index, values in enumerate(source["rows"]):
            selected = {**source, "selected_row_index": index, "selected_row": values}
            row = self.evidence_for_block(evidence["unit_ids"][0], selected)
            # Preserve root/safety priority, substitutions, conflict markings,
            # unit membership and every other canonical policy field.
            view = {**evidence, **{key: row[key] for key in (
                "evidence_id", "text", "embedding_text", "source_segments", "page_spans", "source_chunk_ids")}}
            if "locations" in row:
                view["locations"] = row["locations"]
            view.update({"parent_table_evidence_id": evidence["evidence_id"],
                         "row_index": index + 1, "parent_table_row_count": len(source["rows"]),
                         "table_headers": list(source["headers"]), "table_caption": source.get("heading"),
                         "view_kind": "table_row"})
            views.append(view)
        return views
