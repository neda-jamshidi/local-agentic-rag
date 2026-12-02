"""Synthetic retrieval and instruction-boundary checks, with no customer corpus."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from local_rag.core.observability import log_context
from local_rag.retrieval.hybrid import reciprocal_rank_fusion
from local_rag.retrieval.normalization import normalize_query
from local_rag.generation.physical_instructions import physical_instruction_match
from local_rag.optimized_pipeline import validate_options


class RetrievalGuardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        context = log_context(root=Path(temp.name), request_id='TEST-public')
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)

    def candidate(self, key, version='v1', score=1):
        return {'chunk_id': key, 'version_id': version, 'score': score}

    def test_rrf_uses_ranks_and_does_not_mutate_candidates(self):
        branches = {'lexical': [self.candidate('a', score=1000), self.candidate('b', score=500)],
                    'semantic': [self.candidate('b', score=.9), self.candidate('a', score=.8)]}
        before = deepcopy(branches)
        result = reciprocal_rank_fusion(branches, k=60)
        self.assertEqual(branches, before)
        self.assertEqual([r['chunk_id'] for r in result], ['a', 'b'])
        self.assertAlmostEqual(result[0]['rrf_score'], 1/61 + 1/62)

    def test_duplicate_hit_has_no_additional_vote(self):
        a = self.candidate('a')
        result = reciprocal_rank_fusion({'lexical': [a, a]})
        self.assertAlmostEqual(result[0]['rrf_score'], 1/61)

    def test_conflicting_versions_fail_closed(self):
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion({'lexical': [self.candidate('a')], 'semantic': [self.candidate('a', 'v2')]})

    def test_invalid_fusion_parameters_rejected(self):
        for options in ({'k': 0}, {'k': True}, {'top_k': 0}):
            with self.assertRaises(ValueError):
                reciprocal_rank_fusion({}, **options)

    def test_wrapping_quote_normalization_preserves_technical_code(self):
        normalized = normalize_query('"Dove si trova il sensore ZX-901?"')
        self.assertEqual(normalized, 'Dove si trova il sensore ZX-901?')

    def test_active_and_passive_physical_instructions_are_detected(self):
        for text in ('Sostituisci il sensore.', 'Il sensore deve essere sostituito.',
                     'Occorre scollegare il connettore.', 'La valvola va regolata.'):
            with self.subTest(text=text):
                self.assertTrue(physical_instruction_match(text))

    def test_fault_description_is_not_an_instruction(self):
        self.assertFalse(physical_instruction_match('Possibile causa: sensore scollegato.'))

    def test_negated_warning_does_not_hide_later_instruction(self):
        self.assertFalse(physical_instruction_match('Non sostituire il sensore.'))
        self.assertTrue(physical_instruction_match('Non sostituire il sensore. Quindi apri il riparo.'))

    def test_option_contract_keeps_cache_misses_enabled_by_default(self):
        self.assertFalse(validate_options()['cache_only'])
        with self.assertRaises(ValueError):
            validate_options(cache_only=True, use_cache=False)
        with self.assertRaises(ValueError):
            validate_options(prompt_limit=4000, output_tokens=800)


if __name__ == '__main__':
    unittest.main()
