"""Synthetic identifiers must not inherit hidden corpus-specific ownership."""
import unittest
from pydantic import ValidationError
from local_rag.agentic.routing import classify
from local_rag.mock_services.schemas import WorkOrderPayload
from local_rag.ingestion.extract import extract_references
from local_rag.generation.grounding import _messages


class NeutralConfigurationTests(unittest.TestCase):
    def test_inventory_accepts_generic_technical_code_in_explicit_search(self):
        route = classify({'message': 'Stock PART-901?', 'intent': 'auto'}, {})
        self.assertEqual(route['route'], 'inventory')
        self.assertEqual(route['request']['part_query'], 'PART-901')

    def test_two_parts_require_clarification(self):
        route = classify({'message': 'Stock PART-901 e UNIT-902?', 'intent': 'auto'}, {})
        self.assertEqual(route['route'], 'clarification')

    def test_part_reference_schema_is_bounded_and_not_a_permission(self):
        base = {'asset_id':'SIM-ASSET-001', 'title':'Synthetic record', 'user_report':'Synthetic report'}
        self.assertEqual(WorkOrderPayload(**base, warehouse_codes=['part-901']).warehouse_codes, ['PART-901'])
        for codes in (['PART-901', 'part-901'], ['../private'], ['a' * 65]):
            with self.subTest(codes=codes), self.assertRaises(ValidationError):
                WorkOrderPayload(**base, warehouse_codes=codes)

    def test_references_preserve_explicit_document_without_invented_owner(self):
        refs = extract_references('[DOC-X] procedure PROC-901; see Table T-22.', 'DOC-Y')
        proc = next(ref for ref in refs if ref['kind'] == 'procedure')
        self.assertEqual(proc['target_document_hint'], 'DOC-X')
        self.assertEqual(proc['resolution_status'], 'unresolved')
        standalone = extract_references('Procedure P-99.', 'DOC-Y')[0]
        self.assertEqual(standalone['target_document_hint'], 'DOC-Y')
        self.assertTrue(standalone['hint_is_not_resolution'])

    def test_unreviewed_prompt_does_not_inherit_source_authority(self):
        messages = _messages('Informazioni?', [], {'status':'partial', 'allow_procedure':False,
                             'authority_review_status':'unreviewed_upload'}, omitted_mandatory=0)
        self.assertIn('non trasferire regole da altre fonti', messages[0]['content'])
        self.assertIn('allow_procedure', messages[1]['content'])
