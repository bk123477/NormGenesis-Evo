import json
from pathlib import Path
import tempfile
import unittest
from scripts.benchmarks.audit_test_leakage import audit


class BenchmarkLeakageTests(unittest.TestCase):
    def test_detects_cross_source_exact_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);contexts=root/'test';training=root/'train'
            contexts.write_text(json.dumps({'item_id':'test1','messages':[{}, {'content':json.dumps({'target_utterance':'Same text!'})}]})+'\n')
            training.write_text(json.dumps({'id':'train1','messages':[{'content':'same text'}]})+'\n')
            r=audit([contexts],[training]);self.assertEqual(r['benchmarks'][0]['exact_matches'][0]['training_ids'],['train1'])
