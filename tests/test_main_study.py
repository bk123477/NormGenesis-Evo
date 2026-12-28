import json
from pathlib import Path
import tempfile
import unittest
from scripts.run_study import materialize
from normgenesis.core import load_config,initialize,schedule


class MainStudyTests(unittest.TestCase):
    def test_pairing_isolation_and_fixed_material(self):
        row=dict(id='US-train-a',family='US-train-a',scope='a',country='US',split='train',context='Two peers talk',probe='Later meeting',behavior='ask first',relationship='peers',review_status='engineering_reviewed')
        with tempfile.TemporaryDirectory() as tmp:
            jobs=materialize([row],Path(tmp))
            self.assertEqual(len(jobs),8)
            configs=[load_config(j['config']) for j in jobs]
            plans=[schedule(c,initialize(c)) for c in configs]
            self.assertTrue(all(x==plans[0] for x in plans))
            self.assertNotEqual(plans[0][0]['scenario']['context'], plans[0][1]['scenario']['context'])
            self.assertNotIn(row['probe'], plans[0][1]['scenario']['context'])
            self.assertTrue(all(len(c['packs'][0]['scenarios'])==1 for c in configs))
            self.assertTrue(all(c['paid_budget'] for c in configs))
            self.assertEqual(materialize([row],Path(tmp)),jobs)
            alt=materialize([row],Path(tmp)/'replicate',replicate=1,update_rate=.25)
            altcfg=load_config(alt[0]['config'])
            self.assertNotEqual(altcfg['seed'],configs[0]['seed'])
            self.assertEqual(altcfg['update_rate'],.25)
            self.assertEqual([c['belief_samples'] for c in altcfg['packs'][0]['cells']], [c['belief_samples'] for c in configs[0]['packs'][0]['cells']])
            with self.assertRaises(ValueError):
                materialize([dict(row,context='Changed')],Path(tmp))
            with self.assertRaises(ValueError):
                materialize([dict(row,review_status='pending')],Path(tmp)/'new')

    def test_usage_is_measured_from_each_condition(self):
        import sqlite3
        from scripts.run_study import usage_report
        from normgenesis.core import connect
        with tempfile.TemporaryDirectory() as tmp:
            db=connect(Path(tmp)/'run.sqlite')
            db.execute('INSERT INTO calls VALUES (?,?,?,?,?)',('id','{}','{}',json.dumps({'prompt_tokens':100,'completion_tokens':20,'cost':.001}),'turn'))
            db.commit();db.close()
            report=usage_report(tmp)
            self.assertEqual(report['successful_calls'],1)
            self.assertEqual(report['input_tokens'],100)
            self.assertEqual(report['reported_api_cost_usd'],.001)

    def test_runner_uses_parallel_jobs_and_restores_recovery_hook(self):
        import hashlib,os,threading,time
        from unittest.mock import patch
        from scripts import run_study
        from normgenesis import core
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'scripts').mkdir();(root/'scripts/resilience.py').write_text('test')
            (root/'.env').write_text('')
            source=root/'source.jsonl';source.write_text(json.dumps({'id':'US-train-00','split':'train','country':'US'})+'\n')
            dest=root/'study';dest.mkdir()
            old_policy=dest/'recovery-policy-v1.json';old_policy.write_text(json.dumps({'core_fingerprint':core.code_fingerprint()}))
            prior_hash=hashlib.sha256(old_policy.read_bytes()).hexdigest()
            jobs=[{'config':str(i),'output':str(i),'condition':'static'} for i in range(6)]
            active=maximum=0;lock=threading.Lock();original=core.checked_call
            def run_fake(*args):
                nonlocal active,maximum
                with lock:active+=1;maximum=max(maximum,active)
                time.sleep(.02)
                with lock:active-=1
            old=Path.cwd()
            try:
                with patch.object(run_study,'ROOT',root),patch.object(run_study,'materialize',return_value=jobs), \
                     patch.object(run_study,'run',side_effect=run_fake),patch.object(run_study,'summarize',return_value={}), \
                     patch.object(run_study,'usage_report',return_value={}),patch('builtins.print'):
                    run_study.execute(source=source,folder=dest,workers=3)
                self.assertGreater(maximum,1)
                self.assertLessEqual(maximum,3)
                self.assertIs(core.checked_call,original)
                self.assertEqual(json.loads((dest/'progress.json').read_text())['state'],'generation_complete')
                self.assertEqual(hashlib.sha256(old_policy.read_bytes()).hexdigest(),prior_hash)
                self.assertEqual(json.loads((dest/'recovery-policy-v2.json').read_text())['prior_policy_v1_sha256'],prior_hash)
            finally:os.chdir(old)
