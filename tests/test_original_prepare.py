import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from scripts.prepare_original import prepare, parse_dialogue


class OriginalPrepareTests(unittest.TestCase):
    def test_ambiguous_lines_are_not_silently_merged(self):
        for text in ['A: hi\n(narration)\nB: yes', 'A: hi\nB: yes\nC: hello', 'A: hi\nA: again\nB: yes']:
            self.assertIsNone(parse_dialogue(text)[0])
        self.assertEqual(len(parse_dialogue('甲：你好\\n乙：您好')[0]), 2)

    def test_stage_directions_are_visible_but_never_targets(self):
        turns,reason=parse_dialogue('A: hi\n(quiet pause)\nB: hello',allow_narration=True)
        self.assertIsNone(reason)
        self.assertEqual(turns[1],{'speaker':'stage_direction','utterance':'(quiet pause)'})
        self.assertIsNone(parse_dialogue('A: hi\n---\nB: hello',allow_narration=True)[0])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'dataset/American/data.json';p.parent.mkdir(parents=True)
            p.write_text(json.dumps([{'dialogue':'A: hi\n(quiet pause)\nB: hello'}]))
            (root/'manifest.json').write_text(json.dumps({'revision':'test','files':[{'path':'dataset/American/data.json','sha256':hashlib.sha256(p.read_bytes()).hexdigest()}]}))
            prepare(root,root/'out',allow_narration=True)
            rows=[json.loads(x) for x in (root/'out/candidates.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['messages'][-1]['content'],'hello')
            self.assertIn('quiet pause',rows[0]['messages'][1]['content'])

    def test_no_future_or_summary_and_checksum_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root/'dataset/American/data.json'
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps([{'dialogue':'A: hello\nB: reply\nA: FUTURE', 'situation':'SECRET', 'scenario':'SECRET'}]))
            manifest = {'revision':'test', 'files':[{'path':'dataset/American/data.json','sha256':hashlib.sha256(p.read_bytes()).hexdigest()}]}
            (root/'manifest.json').write_text(json.dumps(manifest))
            prepare(root, root/'out')
            rows = [json.loads(x) for x in (root/'out/candidates.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertNotIn('FUTURE', rows[0]['messages'][1]['content'])
            self.assertNotIn('SECRET', str(rows))
            self.assertIsNone(rows[0]['family'])
            with self.assertRaises(FileExistsError):
                prepare(root, root/'out')
            p.write_text('[]')
            with self.assertRaises(ValueError):
                prepare(root, root/'other')

    def test_unreviewed_import_cannot_reach_training(self):
        from scripts.train_sft import validate_training_rows
        row = {'synthetic_fixture':False, 'split':'train', 'review_status':'pending'}
        with self.assertRaises(ValueError):
            validate_training_rows([row])
        row['review_status'] = 'approved'
        validate_training_rows([row])
        row['split'] = 'test'
        with self.assertRaises(ValueError):
            validate_training_rows([row])
