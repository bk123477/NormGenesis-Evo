import json
from pathlib import Path
import tempfile
import unittest
from scripts.audit_overlap import audit,shingles


class OverlapTests(unittest.TestCase):
    def test_exact_match_and_multilingual_shingles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'dataset/Korean';data.mkdir(parents=True)
            text='두 친구가 공유 주방에서 음식 나눔을 논의합니다.'
            (data/'data.json').write_text(json.dumps([{'scenario':text}],ensure_ascii=False))
            candidates=root/'c.jsonl';candidates.write_text(json.dumps({'id':'x','context':text},ensure_ascii=False)+'\n')
            result=audit(candidates,root)
            self.assertEqual(result['high_overlap_count_0_5'],1)
            self.assertEqual(result['matches'][0]['matches'][0]['jaccard'],1)
            self.assertTrue(shingles(text))
