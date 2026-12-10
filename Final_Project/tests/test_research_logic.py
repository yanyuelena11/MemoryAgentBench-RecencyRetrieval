"""Focused checks of recency gating, evidence selection and reference isolation."""
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
from src.recency_ranking import FactCatalog, RecencyRanker
from prepare_evidence import select_evidence
from replay import messages


class ResearchLogicTests(unittest.TestCase):
    def setUp(self):
        self.chunks = ['1. The capital of Example is Oldtown.',
                       '8. The capital of Example is Newtown.',
                       '9. The capital of Elsewhere is Faraway.']
        self.catalog = FactCatalog('\n'.join(self.chunks))
        self.query = 'What is the capital of Example?'

    def rank(self, scores, mode='conflict-recency'):
        ranker = RecencyRanker(self.catalog, lambda q, fs: scores)
        return ranker.rank(self.query, [(c, 0.2) for c in self.chunks], mode=mode, top_k=3)

    def test_bonus_requires_matching_conflict(self):
        _, trace = self.rank((0.8, 0.8, 0.99))
        facts = {f['serial']: f for c in trace['chunks'] for f in c['facts']}
        self.assertGreater(facts[8]['bonus'], facts[1]['bonus'])
        self.assertEqual(facts[9]['bonus'], 0)
        self.assertTrue(trace['conflict_detected'])

    def test_relevance_can_outweigh_recency_and_threshold_gates(self):
        selected, _ = self.rank((0.99, 0.6, 0.1))
        self.assertEqual(selected[0], self.chunks[0])
        _, trace = self.rank((0.8, 0.4, 0.1))
        latest = next(f for c in trace['chunks'] for f in c['facts'] if f['serial'] == 8)
        self.assertEqual(latest['bonus'], 0)

    def test_consolidation_removes_old_matching_versions(self):
        evidence, fallback = select_evidence(self.catalog, self.query, self.chunks)
        self.assertFalse(fallback)
        self.assertEqual(evidence['relevant-facts'], self.chunks[:2])
        self.assertEqual(evidence['consolidated-facts'], [self.chunks[1]])
        self.assertEqual(evidence['full-passages'], self.chunks)

    def test_unsupported_relation_falls_back(self):
        evidence, fallback = select_evidence(self.catalog, 'Who employs Example?', self.chunks)
        self.assertTrue(fallback)
        self.assertEqual(evidence['consolidated-facts'], self.chunks)

    def test_reference_is_never_sent_to_model(self):
        record = {'prompt': self.query, 'reference': ['secret-reference']}
        first = messages(record, self.chunks, 'system')
        record['reference'] = ['different-reference']
        self.assertEqual(messages(record, self.chunks, 'system'), first)
        self.assertNotIn('secret-reference', str(first))


if __name__ == '__main__':
    unittest.main()
