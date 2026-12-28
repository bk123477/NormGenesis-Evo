import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts.collect_training import collect


class CollectTests(unittest.TestCase):
    def test_preflight_blocks_missing_runs_and_preserves_matched_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'run';run.mkdir()
            job={'split':'train','output':str(run),'family':'fam','condition':'evo','model_index':1}
            (root/'study-manifest.json').write_text(json.dumps({'jobs':[job]}))
            with self.assertRaises(ValueError):collect(root,root/'bad')
            (run/'run.sqlite').touch()
            def export(out,path,view):
                row={'id':'turn','split':'train','messages':[{'role':'assistant','content':'ok'}]}
                Path(path).write_text(json.dumps(row)+'\n')
            with patch('scripts.collect_training.events',return_value=[{'split':'train'},{'split':'train'}]),patch('scripts.collect_training.export_dataset',side_effect=export):
                r=collect(root,root/'result')
            a=json.loads((root/'result/evo.full.jsonl').read_text());b=json.loads((root/'result/evo.no_history.jsonl').read_text())
            self.assertEqual(a['id'],b['id']);self.assertEqual(a['id'],'fam:model1:turn')
            self.assertEqual(r['training_jobs'],1)
