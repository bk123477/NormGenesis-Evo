import json
from collections import Counter
from pathlib import Path
import unittest
from scripts.build_study import validate_scenario


class StudyScenarioTests(unittest.TestCase):
    def test_prespecified_counts_and_distinct_seed_ids(self):
        seeds=json.loads((Path(__file__).resolve().parents[1]/'configs/study/scenario-seeds.json').read_text())
        self.assertEqual(len({r['id'] for r in seeds}),156)
        counts=Counter((r['country'],r['split']) for r in seeds)
        for country in ['US','CN','KR']:
            for split,n in [('train',12),('dev',4),('test',36)]:
                self.assertEqual(counts[country,split],n)
        self.assertEqual(len({r['topic'] for r in seeds}),156)

    def test_schema_and_followup(self):
        good=dict(context='A setting',relationship='peers',behavior='ask first',probe='A later meeting')
        validate_scenario(good)
        for bad in [dict(good,probe='A setting'),dict(good,behavior=[]),dict(good,hidden_answer='agree')]:
            with self.assertRaises(ValueError):
                validate_scenario(bad)

    def test_review_manifest_hashes_original_before_replacements(self):
        import tempfile
        from unittest.mock import patch
        from scripts import finalize_scenarios as finalizer
        from normgenesis.backend import digest
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for d in ['outputs/study/scenario-v1','outputs/study/scenario-screen-v1','outputs/study/scenario-repair-v1','configs/study']:
                (root/d).mkdir(parents=True)
            rows=[];screens=[]
            for country in ['US','CN','KR']:
                for split,n in [('train',12),('dev',4),('test',36)]:
                    for i in range(n):
                        ident=f'{country}-{split}-{i}'
                        rows.append(dict(id=ident,country=country,split=split,context='context '+ident,behavior='action '+ident,probe='later '+ident,relationship='peers'))
                        screens.append(dict(id=ident,topic_fit=True,clear_behavior=True,followup_relevant=True,neutral_start=True))
            def lines(path,objects):path.write_text(''.join(json.dumps(x)+'\n' for x in objects))
            lines(root/'outputs/study/scenario-v1/scenarios.jsonl',rows)
            lines(root/'outputs/study/scenario-screen-v1/reviews.jsonl',screens)
            lines(root/'outputs/study/scenario-repair-v1/repairs.jsonl',[])
            (root/'configs/study/review-findings.json').write_text('{}')
            (root/'configs/study/manual-fixes.json').write_text(json.dumps({rows[0]['id']:{'context':'changed context'}}))
            with patch.object(finalizer,'ROOT',root),patch('builtins.print'):finalizer.main()
            report=json.loads((root/'outputs/study/scenario-review-report.json').read_text())
            self.assertEqual(report['candidate_hash'],digest(rows))
            self.assertNotEqual(report['candidate_hash'],report['frozen_hash'])
