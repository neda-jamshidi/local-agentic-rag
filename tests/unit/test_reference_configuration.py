"""Generic, synthetic structural-policy tests without customer documents."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from local_rag.references.expand import expand_dependencies, select_roots


class FakeRegistry:
    def __init__(self, definition=None, *, unreviewed=()):
        self.definition = {"registry_id": "synthetic-review", "reviewed_versions": {"GUIDE": "g1", "POLICY": "p1"},
                           "units": {
                               "GUIDE:task": {"document_id": "GUIDE", "selector": {"procedure_id": "PROC-1"}},
                               "POLICY:rule": {"document_id": "POLICY", "selector": {"section": "R"}, "safety": True},
                               "POLICY:authority": {"document_id": "POLICY", "selector": {"section": "A"}, "safety": True}},
                           "edges": []}
        if definition:
            self.definition.update(deepcopy(definition))
        self.units = self.definition["units"]
        self.edges = self.definition["edges"]
        self.reviewed_versions = self.definition["reviewed_versions"]
        self.unreviewed_documents = set(unreviewed)
        self.reviewed_documents = {"GUIDE", "POLICY"} - self.unreviewed_documents
        self.upload_units = {}
        self.blocks = {unit: [{"block_id": unit + "-block", "kind": "text", "text": "Synthetic conveyor inspection information", "step_number": 1}]
                       for unit in self.units}
        for unit, value in self.units.items():
            if value.get("review_status") == "unreviewed_upload":
                self.upload_units[unit + "-block"] = unit

    def resolve_unit(self, unit):
        if self.units.get(unit, {}).get("available") is False:
            return []
        return self.blocks.get(unit, [])

    def source_evidence_ids(self, unit, selector=None):
        blocks = self.resolve_unit(unit)
        if selector and selector.get("step_numbers"):
            blocks = [block for block in blocks if block.get("step_number") in selector["step_numbers"]]
        if selector and selector.get("block_ids"):
            blocks = [block for block in blocks if block["block_id"] in selector["block_ids"]]
        return [self.evidence_for_block(unit, block)["evidence_id"] for block in blocks]

    def evidence_for_block(self, unit, block):
        alias = self.units[unit]["document_id"]
        return {"evidence_id": "E-" + block["block_id"], "unit_ids": [unit], "text": block["text"],
                "priority": "safety" if self.units[unit].get("safety") else "dependency",
                "document_id": alias, "block_ids": [block["block_id"]], "references": block.get("references", [])}

    def context_views(self, evidence):
        return [deepcopy(evidence)]


class ReferenceConfigurationTests(unittest.TestCase):
    def snapshot(self):
        return SimpleNamespace(generation_id="gen-test", generation={"versions": {"GUIDE": "g1", "POLICY": "p1"}})

    def chunk(self, unit="GUIDE:task"):
        alias = unit.split(":")[0]
        return {"document_id": alias, "version_id": {"GUIDE": "g1", "POLICY": "p1"}[alias],
                "generation_id": "gen-test", "block_ids": [unit + "-block"],
                "text": "Synthetic conveyor inspection information"}

    def expand(self, registry, *, question="Conveyor inspection information", chunks=None, **config):
        with patch("local_rag.references.expand.StructuralRegistry", return_value=registry):
            return expand_dependencies(Path("."), self.snapshot(), question,
                                       [self.chunk()] if chunks is None else chunks, config)

    def conflict_registry(self, *, missing_governing=False):
        registry = FakeRegistry({"conflicts": [{"conflict_id": "synthetic-incompatibility", "when_any_units": ["GUIDE:task"],
                                  "source_units": ["GUIDE:task", "POLICY:rule"], "governing_unit": "POLICY:authority",
                                  "description": "Reviewed synthetic documents prescribe incompatible conditions."}],
                                  "safety_precedence": {"source_unit": "POLICY:authority", "text": "Synthetic reviewed policy governs."},
                                  "escalation": [{"role": "Synthetic reviewer", "reason": "Review documented incompatibility.",
                                                  "source_unit": "POLICY:authority", "on": ["conflict"]}]})
        if missing_governing:
            registry.units["POLICY:authority"]["available"] = False
        return registry

    def test_explicit_configured_structure_identifier_selects_no_invented_alias(self):
        registry = FakeRegistry()
        roots, intent = select_roots("Describe PROC-1", [], registry)
        self.assertEqual(roots, ["GUIDE:task"])
        self.assertEqual(intent["kind"], "ranked_entry")
        roots, _ = select_roots("Describe UNKNOWN-99", [], registry)
        self.assertEqual(roots, [])

    def test_ranked_blocks_resolve_private_selectors_without_hardcoded_document_names(self):
        registry = FakeRegistry()
        roots, _ = select_roots("Conveyor inspection information", [self.chunk()], registry)
        self.assertEqual(roots, ["GUIDE:task"])
        result = self.expand(registry)
        self.assertEqual(result["resolved_units"], ["GUIDE:task"])
        self.assertFalse(result["policy"]["allow_procedure"])
        self.assertTrue(result["policy"]["safety_precedence"].startswith("Not established"))
        self.assertEqual(result["policy"]["escalation"], [])

    def test_generic_intent_selects_only_privately_configured_roots(self):
        registry = FakeRegistry({"entry_rules": [{"rule_id": "synthetic-protection", "intent_kinds": ["protective_equipment"],
                                                "root_units": ["POLICY:rule"]}]})
        roots, intent = select_roots("What PPE is required?", [], registry)
        self.assertEqual(roots, ["POLICY:rule"])
        self.assertEqual(intent["kind"], "protective_equipment")
        self.assertEqual(select_roots("What PPE is required?", [], FakeRegistry())[0], [])
        self.assertEqual(select_roots("How do I open the guard?", [], FakeRegistry())[1]["kind"], "hazardous_access")

    def test_entry_rule_requires_both_configured_term_and_intent_constraints(self):
        registry = FakeRegistry({"entry_rules": [{"rule_id": "synthetic-specific", "match_terms": ["Conveyor"],
                                                "intent_kinds": ["communication"], "root_units": ["POLICY:rule"]}]})
        self.assertEqual(select_roots("Notify about conveyor", [], registry)[0], ["POLICY:rule"])
        self.assertEqual(select_roots("Conveyor inspection", [], registry)[0], [])
        self.assertEqual(select_roots("Notify about pump", [], registry)[0], [])

    def test_reviewed_conflict_fetches_missing_ranked_sources_and_governing_evidence(self):
        result = self.expand(self.conflict_registry())
        self.assertEqual(set(result["resolved_units"]), {"GUIDE:task", "POLICY:rule", "POLICY:authority"})
        conflict = result["conflicts"][0]
        self.assertTrue(conflict["provenance_complete"])
        self.assertEqual(len(conflict["evidence_ids"]), 3)
        self.assertEqual(conflict["governing_source"], "POLICY")
        self.assertEqual(result["policy"]["status"], "conflict")
        self.assertEqual(result["policy"]["escalation"][0]["role"], "Synthetic reviewer")
        self.assertEqual(result["policy"]["safety_precedence"], "Synthetic reviewed policy governs.")
        self.assertFalse(result["policy"]["allow_procedure"])

    def test_missing_governing_source_never_establishes_precedence_or_role(self):
        result = self.expand(self.conflict_registry(missing_governing=True))
        conflict = result["conflicts"][0]
        self.assertFalse(conflict["provenance_complete"])
        self.assertEqual(conflict["governing_source"], "not established")
        self.assertNotIn("incompatible conditions", conflict["description"])
        self.assertTrue(result["policy"]["safety_precedence"].startswith("Not established"))
        self.assertEqual(result["policy"]["escalation"], [])
        self.assertFalse(result["coverage"]["complete_structural_expansion"])
        self.assertTrue(any(row["unit_id"] == "POLICY:authority" for row in result["missing"]))

    def test_unreviewed_upload_does_not_inherit_configured_conflicts_or_authority(self):
        registry = self.conflict_registry()
        registry.unreviewed_documents = {"GUIDE"}
        registry.reviewed_documents = {"POLICY"}
        registry.units["GUIDE:task"]["review_status"] = "unreviewed_upload"
        registry.upload_units["GUIDE:task-block"] = "GUIDE:task"
        result = self.expand(registry)
        self.assertEqual(result["resolved_units"], ["GUIDE:task"])
        self.assertEqual(result["conflicts"], [])
        self.assertEqual(result["policy"]["escalation"], [])
        self.assertEqual(result["policy"]["authority_review_status"], "unreviewed_upload")
        self.assertTrue(result["policy"]["safety_precedence"].startswith("Not established"))
        self.assertFalse(result["policy"]["allow_procedure"])

    def test_unreviewed_procedural_question_abstains_without_inheriting_authority(self):
        registry = FakeRegistry()
        registry.unreviewed_documents = {"GUIDE"}
        registry.reviewed_documents = {"POLICY"}
        registry.units["GUIDE:task"]["review_status"] = "unreviewed_upload"
        registry.upload_units["GUIDE:task-block"] = "GUIDE:task"
        result = self.expand(registry, question="How do I perform conveyor inspection?")
        self.assertEqual(result["policy"]["status"], "abstained")
        self.assertFalse(result["policy"]["allow_procedure"])

    def test_upload_references_are_missing_until_explicit_review(self):
        registry = FakeRegistry()
        registry.unreviewed_documents = {"GUIDE"}
        registry.reviewed_documents = {"POLICY"}
        registry.units["GUIDE:task"]["review_status"] = "unreviewed_upload"
        registry.upload_units["GUIDE:task-block"] = "GUIDE:task"
        registry.blocks["GUIDE:task"][0]["references"] = [{"text": "Separate synthetic procedure"}]
        result = self.expand(registry)
        self.assertFalse(result["coverage"]["complete_structural_expansion"])
        self.assertEqual(result["missing"][0]["review_status"], "unresolved_upload_reference")

    def test_mixed_reviewed_upload_roots_are_refused(self):
        registry = FakeRegistry()
        registry.units["GUIDE:task"]["review_status"] = "unreviewed_upload"
        with self.assertRaisesRegex(ValueError, "cannot be implicitly combined"):
            self.expand(registry, root_units=["GUIDE:task", "POLICY:rule"])

    def test_wrong_generation_or_source_version_cannot_select_evidence(self):
        for field in ("generation_id", "version_id"):
            chunk = {**self.chunk(), field: "other"}
            with self.assertRaisesRegex(ValueError, "pinned source"):
                self.expand(FakeRegistry(), chunks=[chunk])

    def test_missing_dependency_cycles_and_limits_block_complete_coverage(self):
        registry = FakeRegistry({"edges": [
            {"edge_id": "a", "from": "GUIDE:task", "to": "POLICY:rule"},
            {"edge_id": "b", "from": "POLICY:rule", "to": "GUIDE:task"},
            {"edge_id": "c", "from": "GUIDE:task", "to": "external:missing"}]})
        result = self.expand(registry)
        self.assertTrue(result["limits"]["cycles"])
        self.assertTrue(result["missing"])
        self.assertFalse(result["coverage"]["complete_structural_expansion"])
        limited = self.expand(registry, max_hops=0)
        self.assertTrue(limited["limits"]["truncated"])
        self.assertFalse(limited["coverage"]["complete_structural_expansion"])

    def test_provenance_backed_substitution_retains_order_and_replacement(self):
        registry = FakeRegistry({"substitutions": [{"applies_when_unit": "GUIDE:task", "source_unit": "GUIDE:task", "source_step": 1,
                                                   "replaces_unit": "POLICY:rule", "replaces_steps": [1],
                                                   "replacement_unit": "POLICY:authority", "replacement_steps": [1]}],
                                 "conditions": [{"unit": "GUIDE:task", "source_step": 1, "condition": "Only for the synthetic test condition"}]})
        result = self.expand(registry)
        self.assertTrue(result["substitutions"][0]["provenance_complete"])
        replacement = next(row for row in result["evidence"] if row["unit_ids"] == ["POLICY:rule"])
        self.assertTrue(replacement["superseded_for_execution"])
        self.assertEqual(result["conditions"][0]["status"], "preserved_not_assumed")
        self.assertTrue(all(not row["execution_authorized"] for row in result["procedure_sequences"]))

    def test_incomplete_substitution_does_not_silently_supersede_source_steps(self):
        registry = FakeRegistry({"substitutions": [{"applies_when_unit": "GUIDE:task", "source_unit": "GUIDE:task", "source_step": 1,
                                                   "replaces_unit": "POLICY:rule", "replaces_steps": [1],
                                                   "replacement_unit": "POLICY:authority", "replacement_steps": [99]}]})
        result = self.expand(registry)
        self.assertFalse(result["substitutions"][0]["provenance_complete"])
        self.assertFalse(any(row.get("superseded_for_execution") for row in result["evidence"]))
        self.assertFalse(result["coverage"]["complete_structural_expansion"])

    def test_conflict_configuration_cannot_grant_procedure_permission(self):
        registry = self.conflict_registry()
        registry.definition["conflicts"][0]["status"] = "resolved"
        with self.assertRaisesRegex(ValueError, "unresolved reviewed conflicts"):
            self.expand(registry)


if __name__ == "__main__":
    unittest.main()
