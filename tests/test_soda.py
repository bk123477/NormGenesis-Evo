import json
import unittest
from scripts.benchmarks.prepare_soda import examples


class SodaTests(unittest.TestCase):
    def test_next_turn_has_only_previous_turns_and_no_narrative(self):
        row={'original_index':1,'dialogue':['A first','B second','A future'], 'speakers':['A','B','A'], 'narrative':'PRIVATE'}
        rows=examples(row);self.assertEqual(len(rows),2)
        prompt=rows[0]['messages'][1]['content']
        self.assertNotIn('A future',prompt);self.assertNotIn('PRIVATE',str(rows))
        self.assertEqual(rows[0]['messages'][-1]['content'],'B second')
        self.assertFalse(examples(dict(row,speakers=['A'])))
