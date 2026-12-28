import json
import unittest
from scripts.prepare_baseline import transform


class BaselinePreparationTests(unittest.TestCase):
    def test_remove_directions_and_preserve_turn_order(self):
        public={'speaker':'Kim','conversation':[{'speaker':'Lee','utterance':'(waves) Hello'}, {'speaker':'stage_direction','utterance':'(pause)'}]}
        row={'messages':[{'role':'system','content':'x'},{'role':'user','content':json.dumps(public)},{'role':'assistant','content':'(smiling) Hi'}]}
        result=transform(row)
        x=json.loads(result['messages'][1]['content'])
        self.assertEqual(x['conversation'],[{'speaker':'speaker_1','utterance':'Hello'}])
        self.assertEqual(x['speaker'],'speaker_2')
        self.assertEqual(result['messages'][-1]['content'],'Hi')
        self.assertEqual(result['review_scope'],'automated_structural_only_no_human_validation')
        row['messages'][-1]['content']='(silent)'
        self.assertIsNone(transform(row))

    def test_balanced_preparation_produces_provenance_report(self):
        import tempfile
        from pathlib import Path
        from scripts.prepare_baseline import prepare
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rows=[]
            for country in ['US','CN','KR']:
                for kind in ['adherence','v2r','violation']:
                    public={'speaker':'B','conversation':[{'speaker':'A','utterance':'Hello'}]}
                    rows.append({'source_id':f'{country}/dialogue_{kind}.json:0','country':country,'messages':[{'role':'system','content':'x'},{'role':'user','content':json.dumps(public)},{'role':'assistant','content':'Hi'}]})
            source=root/'source.jsonl';source.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            overlap=root/'overlap.json';overlap.write_text(json.dumps({'high_overlap_count_0_5':0,'exact_internal_duplicate_excess':0}))
            result=prepare(source,overlap,root/'out',n=1)
            self.assertEqual(result['examples'],9)
            self.assertTrue((root/'out/report.json').exists())
