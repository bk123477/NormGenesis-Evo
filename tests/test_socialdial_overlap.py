import json
from pathlib import Path
import tempfile
import unittest
from scripts.benchmarks.filter_socialdial_overlap import filter_items


class SocialDialOverlapTests(unittest.TestCase):
    def test_overlapping_item_removed_for_every_system(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            contexts=[{'item_id':str(i),'messages':[{}, {'content':json.dumps({'target_utterance':x})}]} for i,x in enumerate(['Hello!','different'])]
            labels=[{'item_id':str(i),'label':'violation'} for i in range(2)]
            train=[{'id':'train1','messages':[{'content':'hello'}]}]
            paths=[root/x for x in ['contexts','gold','train']]
            for p,rows in zip(paths,[contexts,labels,train]):p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            filter_items(paths[0],paths[1],[paths[2]],root/'out')
            self.assertEqual(json.loads((root/'out/contexts.jsonl').read_text())['item_id'],'1')
            self.assertEqual(json.loads((root/'out/overlap.json').read_text())['excluded_exact_overlap'][0]['item_id'],'0')
