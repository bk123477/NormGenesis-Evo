import unittest
from scripts.audit_scenario_splits import audit


class ScenarioSplitAuditTests(unittest.TestCase):
    def test_compares_only_different_splits_in_same_country(self):
        rows=[{'id':'a','country':'KR','split':'train','context':'identical text'},
              {'id':'b','country':'KR','split':'test','context':'identical text'},
              {'id':'c','country':'US','split':'test','context':'identical text'},
              {'id':'d','country':'KR','split':'train','context':'different text'}]
        result=audit(rows,threshold=.9)
        self.assertEqual(result['pairs_examined'],2)
        self.assertEqual(result['pairs_at_or_above_threshold'],1)
        self.assertEqual(result['highest_pairs'][0]['jaccard'],1)
        with self.assertRaises(ValueError):audit(rows+[rows[0]])
