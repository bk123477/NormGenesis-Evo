import unittest
from scripts.review_scenarios import validate


class ScenarioScreenTests(unittest.TestCase):
    def test_missing_and_nonboolean_reviews_rejected(self):
        batch=[{'id':'a'},{'id':'b'}]
        good={'topic_fit':True,'clear_behavior':True,'followup_relevant':True,'neutral_start':True,'issue':''}
        validate(batch,{'reviews':[dict(good,id='a'),dict(good,id='b')]})
        for bad in [[dict(good,id='a'),dict(good,id='a')],[dict(good,id='a',topic_fit='true'),dict(good,id='b')]]:
            with self.assertRaises(ValueError):validate(batch,{'reviews':bad})
