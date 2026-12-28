import json
from pathlib import Path
import tempfile
import unittest
from scripts.benchmarks.prepare_socialdial import prepare,decode_concatenated
from scripts.benchmarks.score_socialdial import score


class SocialDialTests(unittest.TestCase):
    def test_metadata_is_hidden_and_dialogues_disjoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source.json'
            def row(i,label):return {'ID':i,'Norm Rule':{'action':'apologize','context':'accident','norm_type':'SECRET'},
                'Dialogue':[{'Utterance':'hello','Violation Tag':'None'},{'Utterance':'reply','Violation Tag':label}]}
            source.write_text(json.dumps(row(1,'adherence'))+json.dumps(row(2,'violation')))
            self.assertEqual(len(decode_concatenated(source.read_text())),2)
            prepare(source,root/'out',n=1)
            public=(root/'out/contexts.jsonl').read_text()
            self.assertNotIn('SECRET',public);self.assertNotIn('Violation Tag',public)
            self.assertEqual(len(public.splitlines()),2)
    def test_paired_accuracy(self):
        gold={'x':{'source_dialogue_id':1,'label':'violation'},'y':{'source_dialogue_id':2,'label':'adherence'}}
        a={'x':{'response':'violation'},'y':{'response':'adherence'}}
        b={'x':{'response':'adherence'},'y':{'response':'adherence'}}
        self.assertEqual(score(gold,a,b)['paired_accuracy_delta']['estimate'],.5)
