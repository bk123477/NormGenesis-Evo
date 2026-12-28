import json
import unittest
from pathlib import Path
from scripts.study_budget import estimate


class BudgetTests(unittest.TestCase):
    def test_pairing_does_not_inflate_independent_n(self):
        c = json.loads((Path(__file__).resolve().parents[1]/'configs/openrouter/main-design.json').read_text())
        r = estimate(c)
        self.assertEqual(r['independent_families'], 108)
        self.assertEqual(r['calls_by_condition']['evo'], 3024)
        self.assertEqual(r['calls_by_condition']['no_update'], 2160)
        c['generator_families'] *= 2
        more = estimate(c)
        self.assertEqual(more['independent_families'], r['independent_families'])
        self.assertEqual(more['assumed_normal_power'], r['assumed_normal_power'])
        self.assertEqual(more['planned_max_calls'], 2*r['planned_max_calls'])
