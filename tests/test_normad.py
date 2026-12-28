import csv
import json
from pathlib import Path
import tempfile
import unittest
from scripts.benchmarks.prepare_normad import prepare
from scripts.benchmarks.score_normad import score


class NormadTests(unittest.TestCase):
    def test_no_gold_leak_and_invalid_is_incorrect(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source.csv';tos=root/'tos';tos.write_text('terms')
            with source.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['ID','Country','Gold Label','Story','Rule-of-Thumb','Explanation']);w.writeheader()
                w.writerow({'ID':'42','Country':'china','Gold Label':'yes','Story':'A story','Rule-of-Thumb':'A rule','Explanation':'SECRET EXPLANATION'})
            prepare(source,root/'out',tos)
            text=(root/'out/country_only.jsonl').read_text();self.assertNotIn('SECRET EXPLANATION',text);self.assertNotIn('A rule',text)
            row=json.loads(text);self.assertNotIn('label',row)
            self.assertEqual(score({'a':{'country':'CN','label':'yes'}},{'a':{'response':'yes, because'}})['countries']['CN']['invalid'],1)
            self.assertEqual(score({'a':{'country':'CN','label':'yes'}},{'a':{'response':'YES.'}})['macro_country_accuracy'],1)

    def test_paired_delta_and_rule_clusters(self):
        gold={'a':{'country':'CN','label':'yes','cluster_id':'c'},'b':{'country':'CN','label':'no','cluster_id':'c'}}
        full={'a':{'response':'yes'},'b':{'response':'no'}}
        base={'a':{'response':'no'},'b':{'response':'no'}}
        r=score(gold,full,base)
        self.assertEqual(r['paired_accuracy_delta']['estimate'],.5)
        self.assertEqual(r['norm_clusters_by_country'],{'CN':1})
