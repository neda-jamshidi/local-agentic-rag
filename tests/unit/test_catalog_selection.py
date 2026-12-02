"""Synthetic reviewed catalog selection must retain exact row provenance."""
import unittest

from local_rag.agentic.evidence import _catalog
from local_rag.references.registry import StructuralRegistry


def reviewed_catalog(row_key=None, reviewed_version="fixture-v1"):
    """Use the real structural row resolver without filesystem/model fixtures."""
    rows = [["SYNTH-ALPHA", "Fictional component alpha"],
            ["SYNTH-BETA", "Fictional component beta"],
            ["SYNTH-GAMMA", "Fictional component gamma"]]
    headers = ["Inventory ID", "Description"]
    block = {
        "block_id": "fixture-table-block", "kind": "table", "table_id": "T-FIXTURE",
        "page": 2, "headers": headers, "rows": rows,
        "text": "\n".join(" | ".join(row) for row in [headers, *rows]),
    }
    selector = {"kind": "table", "table_id": "T-FIXTURE"}
    if row_key is not None:
        selector["row_key"] = row_key
    structural = object.__new__(StructuralRegistry)
    structural.units = {"fixture-catalog": {"document_id": "SYNTHETIC-CATALOG", "selector": selector}}
    structural.documents = {"SYNTHETIC-CATALOG": {
        "document_id": "SYNTHETIC-CATALOG", "version_id": "fixture-v1",
        "sha256": "0" * 64, "blocks": [block],
    }}
    structural.reviewed_versions = {"SYNTHETIC-CATALOG": reviewed_version}
    structural.definition = {"catalog_mappings": [{
        "unit_id": "fixture-catalog",
        "columns": {"warehouse_code": "Inventory ID", "description": "Description"},
    }]}
    return structural


class CatalogSelectionTests(unittest.TestCase):
    def assert_selected_row(self, row_key, row_number, description):
        items = _catalog(reviewed_catalog(row_key))
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["part_id"], row_key)
        self.assertEqual(items[0]["description"], description)
        provenance = items[0]["identity_provenance"]
        self.assertEqual(provenance, [{
            "document_id": "SYNTHETIC-CATALOG", "version_id": "fixture-v1",
            "sha256": "0" * 64, "page": 2, "table": "T-FIXTURE",
            "row_index": row_number, "block_id": "fixture-table-block",
            "source_text": f"{row_key} | {description}",
        }])

    def test_selected_first_row_does_not_export_other_rows(self):
        self.assert_selected_row("SYNTH-ALPHA", 1, "Fictional component alpha")

    def test_selected_later_row_retains_its_own_provenance(self):
        self.assert_selected_row("SYNTH-GAMMA", 3, "Fictional component gamma")

    def test_whole_table_retains_one_based_row_provenance(self):
        items = _catalog(reviewed_catalog())
        self.assertEqual([item["part_id"] for item in items],
                         ["SYNTH-ALPHA", "SYNTH-BETA", "SYNTH-GAMMA"])
        self.assertEqual([item["identity_provenance"][0]["row_index"] for item in items], [1, 2, 3])
        for item in items:
            self.assertIn(item["part_id"], item["identity_provenance"][0]["source_text"])

    def test_stale_or_missing_version_review_blocks_selected_rows(self):
        for reviewed_version in ("fixture-v0", None):
            for row_key in ("SYNTH-ALPHA", "SYNTH-GAMMA"):
                with self.subTest(reviewed_version=reviewed_version, row_key=row_key):
                    with self.assertRaisesRegex(ValueError, "requires explicit review"):
                        _catalog(reviewed_catalog(row_key, reviewed_version))


if __name__ == "__main__":
    unittest.main()
