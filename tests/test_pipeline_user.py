import tempfile
from pathlib import Path
import unittest
from scripts.pipeline import ensure_generated


class UserPipelineTests(unittest.TestCase):
    def test_preflight_rejects_prior_reservation_overrun(self):
        import sqlite3
        from scripts.pipeline import ledger_usage
        with tempfile.TemporaryDirectory() as tmp:
            ledger=Path(tmp)/'spend.sqlite'
            with sqlite3.connect(ledger) as db:
                db.execute('CREATE TABLE spend (reserved_micro INTEGER, charged_micro INTEGER)')
                db.execute('INSERT INTO spend VALUES (10, 8)')
            self.assertEqual(ledger_usage(ledger),.000008)
            with sqlite3.connect(ledger) as db:db.execute('INSERT INTO spend VALUES (5, 6)')
            with self.assertRaises(RuntimeError):ledger_usage(ledger)

    def test_training_runtime_reports_missing_dependency_before_calls(self):
        from unittest.mock import patch
        from scripts.pipeline import training_runtime
        with patch.dict('sys.modules', {'accelerate':None}):
            with self.assertRaisesRegex(RuntimeError,'로컬 학습 패키지'):
                training_runtime('unused')

    def test_reuse_only_when_input_hash_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';source.write_text('first')
            output=root/'out';marker=root/'marker'
            ensure_generated(output,marker,[source],lambda:output.write_text('result'))
            ensure_generated(output,marker,[source],lambda:self.fail('must reuse'))
            source.write_text('changed')
            with self.assertRaises(ValueError):ensure_generated(output,marker,[source],lambda:None)
            marker.unlink()
            ensure_generated(output,marker,[source],lambda:output.write_text('replacement'))
            preserved=list(root.glob('out.incomplete.*'))
            self.assertEqual(len(preserved),1)
            self.assertEqual(preserved[0].read_text(),'result')

    def test_full_orchestration_with_stubbed_external_commands(self):
        import json,os
        from unittest.mock import patch
        from scripts import pipeline
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);old=Path.cwd()
            def file(path,content='{}'):
                p=root/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content);return p
            file('outputs/study/main-v2/study-manifest.json','{}')
            for path in ['outputs/baselines/normgenesis-balanced-v2/baseline.jsonl','outputs/benchmarks/normdial-balanced-v1/baseline.jsonl','outputs/benchmarks/soda-balanced-v1/baseline.jsonl','outputs/benchmarks/socialdial-prepared-v2/contexts.jsonl','outputs/benchmarks/socialdial-prepared-v2/gold.jsonl','outputs/benchmarks/losona-prepared-v1/naive.jsonl','outputs/benchmarks/losona-prepared-v1/norm_informed.jsonl','outputs/benchmarks/losona-prepared-v1/no_history.jsonl','outputs/benchmarks/losona-prepared-v1/gold.jsonl','outputs/benchmarks/normad-prepared-v2/country_only.jsonl','outputs/benchmarks/normad-prepared-v2/rule_given.jsonl','outputs/benchmarks/normad-prepared-v2/gold.jsonl']:
                file(path,'{}\n')
            calls=[]
            def fake(*args):
                args=list(map(str,args));calls.append(args)
                if args[:2]==['-m','scripts.report_costs']:Path(args[3]).write_text('{}')
                elif args[:2]==['-m','scripts.collect_training']:
                    p=Path(args[3]);p.mkdir(parents=True)
                    for name in ['evo.full','evo.no_history','no_update.full','no_memory.full','static.full']:(p/f'{name}.jsonl').write_text('{}\n')
                elif args[:2]==['-m','scripts.match_training_views']:
                    p=Path(args[5]);p.mkdir(parents=True);(p/'full.jsonl').write_text('{}\n');(p/'no_history.jsonl').write_text('{}\n')
                elif args[:2]==['-m','scripts.prepare_context_free']:Path(args[3]).write_text('{}\n')
                elif args[:2]==['-m','scripts.benchmarks.filter_socialdial_overlap']:
                    p=Path(args[4]);p.mkdir(parents=True);(p/'contexts.jsonl').write_text('{}\n');(p/'gold.jsonl').write_text('{}\n')
                elif args[:2]==['-m','scripts.benchmarks.audit_test_leakage']:Path(args[args.index('--output')+1]).write_text('{"benchmarks":[]}')
                elif args[0]=='scripts/train_sft.py':
                    p=Path(args[3]);p.mkdir(parents=True)
                    (p/'data_budget.json').write_text(json.dumps({'dataset_sha256':pipeline.sha(args[1]),'base_model':args[2], 'requested_budget':int(args[5]),'max_length':int(args[7]),'selection_audit':{'selected_ids_sha256':'same'}}))
                elif args[0]=='scripts/predict.py':Path(args[3]).write_text('{}\n')
                elif args[:2]==['-m','scripts.benchmarks.judge_losona']:
                    p=Path(args[5]);p.mkdir(parents=True);(p/'score.json').write_text('{}');(p/'judgments.jsonl').write_text('{}\n')
                elif args[:2]==['-m','scripts.human_packet']:
                    p=Path(args[5]);p.mkdir(parents=True);(p/'items.jsonl').write_text('{}\n')
                elif args[:2] in [['-m','scripts.benchmarks.score_normad'],['-m','scripts.benchmarks.score_socialdial'],['-m','scripts.benchmarks.compare_losona']]:Path(args[4]).write_text('{}')
            try:
                with patch.object(pipeline,'ROOT',root),patch.object(pipeline,'preflight'),patch.object(pipeline,'command',side_effect=fake),patch('builtins.print'):
                    pipeline.run_all('outputs/pipeline','base',100,512,skip_probes=True)
                self.assertTrue((root/'outputs/pipeline/summary.json').exists())
                self.assertEqual(sum(x[0]=='scripts/train_sft.py' for x in calls),9)
                summary=json.loads((root/'outputs/pipeline/summary.json').read_text())
                self.assertEqual(len(summary['losona_comparisons']),21)
                self.assertEqual(len(summary['normad_comparisons']),14)
                self.assertEqual(len(summary['socialdial_comparisons']),7)
                self.assertTrue(any('evo-vs-evo_no_history' in name for name in summary['losona_comparisons']))
                self.assertEqual(len(list((root/'outputs/pipeline/human-packets').glob('*/items.jsonl'))),2)
                self.assertTrue(all(x[-2:]==['--workers','4'] for x in calls if x[:2] in [['-m','scripts.run_study'],['-m','scripts.benchmarks.judge_losona']]))
            finally:os.chdir(old)
