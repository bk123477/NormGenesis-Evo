import tempfile
import unittest
from pathlib import Path
from normgenesis.metrics import js_divergence, judge_report


class MetricsTests(unittest.TestCase):
    def test_js_limits(self):
        self.assertEqual(js_divergence([1,0], [1,0]), 0)
        self.assertEqual(js_divergence([1,0], [0,1]), 1)
        with self.assertRaises(ValueError):
            js_divergence([0,0], [1,0])

    def test_kappa_and_degenerate_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'scores.csv'
            p.write_text('item_id,country,cell,human,judge\na,KR,c1,1,1\nb,KR,c1,5,5\n')
            self.assertEqual(judge_report(p)['groups'][0]['cohen_kappa'], 1)
            p.write_text('item_id,country,cell,human,judge\na,KR,c1,1,1\n')
            self.assertIsNone(judge_report(p)['groups'][0]['cohen_kappa'])
