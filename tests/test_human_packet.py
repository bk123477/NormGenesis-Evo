import json
from pathlib import Path
import tempfile
import unittest
from scripts.human_packet import packet


class HumanPacketTests(unittest.TestCase):
    def test_blinding_alignment_reproducibility_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = dict(item_id='PRIVATE-CONDITION-1', country='KR', cluster_id='private-family', split='test', synthetic_fixture=False, public_context='공개 대화', secret_belief=.9)
            r = dict(item_id=c['item_id'], country='KR', cluster_id=c['cluster_id'], model='SECRET-MODEL', response='응답1')
            paths = [root/n for n in ['contexts','full','comparison']]
            for p, row in zip(paths, [c,r,dict(r,response='응답2')]):
                p.write_text(json.dumps(row)+'\n')
            for name in ['a','b']:
                packet(*paths,root/name)
            public = (root/'a/items.jsonl').read_text()
            self.assertEqual(public, (root/'b/items.jsonl').read_text())
            for hidden in ['PRIVATE-CONDITION', 'private-family', 'secret_belief', 'SECRET-MODEL', 'full_side']:
                self.assertNotIn(hidden, public)
            key = json.loads((root/'a/private/key.jsonl').read_text())
            item = json.loads(public)
            self.assertEqual(item['candidate_'+key['full_side']], '응답1')
            with self.assertRaises(FileExistsError):
                packet(*paths,root/'a')
            paths[2].write_text(json.dumps(dict(r,cluster_id='WRONG')))
            with self.assertRaises(ValueError):
                packet(*paths,root/'c')
            self.assertFalse((root/'c').exists())

    def test_unblinding_tie_rule_missing_coverage_and_duplicate_rater(self):
        import csv
        from scripts.score_human_packet import aggregate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = root/'key.jsonl'
            key.write_text('\n'.join(json.dumps(dict(item_id=i,source_item_id=i,country='KR',cluster_id=i,full_side='B')) for i in ['x','y']))
            ratings = root/'ratings.csv'
            ratings.write_text('item_id,rater_id,choice,unrateable_reason\nx,1,B,\nx,2,A,\nx,3,tie,\ny,1,unrateable,unknown dialect\n')
            report = aggregate(key,[ratings],root/'scores')
            self.assertFalse(report['complete_coverage'])
            self.assertEqual(report['insufficient_raters'], ['y'])
            with (root/'scores/paired_scores.csv').open() as f:
                self.assertEqual(float(next(csv.DictReader(f))['score']), .5)
            with self.assertRaises(ValueError):
                aggregate(key,[ratings,ratings],root/'duplicate')

    def test_private_norm_clusters_do_not_leak_into_public_packet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            c={'item_id':'item','country':'EN','cluster_id':'item','split':'test','synthetic_fixture':False,'public_context':'public'}
            r={'item_id':'item','country':'EN','cluster_id':'item','response':'text'}
            for name,row in [('context',c),('left',r),('right',r),('clusters',{'item_id':'item','norm_id':'SECRET_NORM'})]:
                (root/name).write_text(json.dumps(row)+'\n')
            packet(root/'context',root/'left',root/'right',root/'packet',clusters=root/'clusters')
            self.assertNotIn('SECRET_NORM',(root/'packet/items.jsonl').read_text())
            self.assertEqual(json.loads((root/'packet/private/key.jsonl').read_text())['cluster_id'],'SECRET_NORM')
