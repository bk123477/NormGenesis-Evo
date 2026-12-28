import unittest
from scripts.benchmarks.prepare_normdial import parse


class NormdialTests(unittest.TestCase):
    def test_english_and_chinese_labels_stripped(self):
        for text in ['Dialogue:\nA: Hello Adhered | positive\nB: Hi Not Relevant | explanation',
                     'Actor of the Norm:\n甲: role\n\n(甲：你好): Adhered | reason\n(乙：您好): Not Relevant | reason']:
            turns,reason=parse(text)
            self.assertIsNone(reason)
            self.assertEqual(len(turns),2)
            self.assertNotIn('Adhered',str(turns))
            self.assertNotIn('reason',str(turns))
            self.assertNotIn('role',str(turns))
    def test_unlabeled_turn_after_dialogue_rejected(self):
        self.assertIsNone(parse('A: Hi Adhered | yes\nB: missing label\nA: Okay Adhered | yes')[0])

    def test_unknown_labels_rejected(self):
        self.assertIsNone(parse('A: Hi typo | xx\nB: Hi Adhered | yy')[0])
