import unittest
from scripts.match_training_views import pair


class MatchViewTests(unittest.TestCase):
    def test_shared_targets_and_budget(self):
        class Tokenizer:
            def apply_chat_template(self,messages,**kwargs):return list(range(len(messages[0]['content'])+len(messages[1]['content'])))
        def row(i,prefix,answer):return {'id':str(i),'split':'train','messages':[{'role':'user','content':prefix},{'role':'assistant','content':answer}]}
        full=[row(1,'longer','a'),row(2,'longer','b')]
        shorter=[row(1,'s','a'),row(2,'s','b')]
        a,b,report=pair(full,shorter,Tokenizer(),8,20,42)
        self.assertEqual(len(a),1)
        self.assertEqual(a[0]['id'],b[0]['id'])
        self.assertLessEqual(report['full_input_tokens'],8)
        shorter[0]['messages'][-1]['content']='wrong'
        with self.assertRaises(ValueError):pair(full,shorter,Tokenizer(),100,20,42)
