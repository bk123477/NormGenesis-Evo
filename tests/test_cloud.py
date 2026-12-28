import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class CloudTests(unittest.TestCase):
    def test_bundle_is_allowlisted_and_detects_changes(self):
        from scripts.cloud import prepare
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'outputs/study/main-v2').mkdir(parents=True)
            (root/'outputs/study/main-v2/progress.json').write_text('{"state":"generation_complete"}')
            (root/'outputs/pipeline-v1/data').mkdir(parents=True)
            (root/'outputs/pipeline-v1/data/report.json').write_text('{"training_jobs":288}')
            (root/'allowed.txt').write_text('data');(root/'.env').write_text('SECRET')
            dest=root/'bundle'
            with patch.object(prepare,'FILES',['allowed.txt']):
                prepare.prepare(dest,root);self.assertFalse((dest/'.env').exists())
                self.assertTrue(prepare.prepare(dest,root)['reused'])
                (root/'second.txt').write_text('second')
                with patch.object(prepare,'FILES',['allowed.txt','second.txt']):
                    prepare.prepare(dest,root)
                    self.assertTrue((dest/'second.txt').is_file())
                    self.assertEqual(len(list(root.glob('bundle.previous.*'))),1)
                (dest/'.env').write_text('not allowed')
                with self.assertRaises(ValueError):prepare.prepare(dest,root)

    def test_backup_detects_changed_files_and_rejects_symlinks(self):
        from scripts.cloud import backup
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'data').write_text('original')
            self.assertEqual(backup.create(root),1);self.assertEqual(backup.verify(root),1)
            (root/'data').write_text('modified')
            with self.assertRaises(ValueError):backup.verify(root)
            (root/'link').symlink_to(root/'data')
            with self.assertRaises(ValueError):backup.create(root)

    def test_prediction_checkpoint_preserves_incomplete_line(self):
        from scripts.cloud.learner import prediction_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'pred.jsonl';rows=[{'item_id':'a'},{'item_id':'b'}];manifest={'model':'test'}
            self.assertEqual(prediction_checkpoint(path,manifest,rows),set())
            path.write_text('{"item_id":"a"}\n{"item_id":')
            self.assertEqual(prediction_checkpoint(path,manifest,rows),{'a'})
            self.assertEqual(len(list(Path(tmp).glob('pred.jsonl.incomplete.*'))),1)
            with self.assertRaises(ValueError):prediction_checkpoint(path,{'model':'changed'},rows)

    def test_no_thinking_template_arguments(self):
        from scripts.cloud.learner import TokenizerView
        class Fake:
            def apply_chat_template(self,*args,**kwargs):return kwargs
        result=TokenizerView(Fake()).apply_chat_template([],tokenize=True)
        self.assertFalse(result['enable_thinking']);self.assertFalse(result['return_dict'])

    def test_failure_still_backs_up_and_stops_instance(self):
        from scripts.cloud import launch
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'configs/cloud').mkdir(parents=True)
            (root/'configs/cloud/a100-study.json').write_text('{"max_runtime_hours":8}')
            (root/'configs/cloud/models.json').write_text('{"qwen35-4b": {}}')
            calls=[]
            def fake(*args,**kwargs):
                calls.append(args)
                if args[0]=='ssh' and 'bootstrap.sh' in args[-1]:raise RuntimeError('simulated failure')
                if args[:2]==('brev','copy') and str(args[2]).startswith('instance:'):
                    (Path(args[3])/'cloud-study-v1').mkdir()
            old=Path.cwd()
            try:
                with patch.object(launch,'ROOT',root),patch.object(launch,'run',side_effect=fake), \
                     patch.object(launch,'wait_stopped'),patch('builtins.print'):
                    with self.assertRaisesRegex(RuntimeError,'simulated failure'):launch.launch('instance',1.98)
                self.assertIn(('brev','stop','instance'),calls)
                record=json.loads((root/'outputs/cloud-results/brev-budget.jsonl').read_text())
                self.assertEqual(record['state'],'stopped')
            finally:os.chdir(old)

    def test_connection_readiness_retries_only_ssh_connection_errors(self):
        import subprocess
        from scripts.cloud import launch
        with patch.object(launch,'remote',side_effect=[subprocess.CalledProcessError(255,'ssh'),None]) as remote, \
             patch.object(launch.time,'sleep'):
            launch.prepare_remote('instance')
            self.assertEqual(remote.call_count,2)
        with patch.object(launch,'remote',side_effect=subprocess.CalledProcessError(1,'ssh')) as remote:
            with self.assertRaises(subprocess.CalledProcessError):launch.prepare_remote('instance')
            self.assertEqual(remote.call_count,1)

    def test_model_download_retries_and_respects_failure(self):
        import subprocess
        from scripts.cloud import run
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);cfg={'model_id':'test','model_revision':'revision'}
            error=subprocess.CalledProcessError(1,'download')
            with patch.object(run,'run_command',side_effect=error) as command,patch.object(run.time,'sleep'):
                with self.assertRaises(subprocess.CalledProcessError):run.download(base,cfg,run.time.monotonic()+60)
                self.assertEqual(command.call_count,3)

    def test_cross_model_effects_validate_backups_and_pair_examples(self):
        import hashlib
        from scripts.cloud import compare_models
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset=root/'outputs/pipeline-v1/socialdial-evalset';dataset.mkdir(parents=True)
            gold=[{'item_id':'a','source_dialogue_id':1,'label':'adherence'},
                  {'item_id':'b','source_dialogue_id':2,'label':'violation'}]
            (dataset/'gold.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in gold))
            (dataset/'contexts.jsonl').write_text('test contexts\n')
            digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            paths=[]
            for index in range(2):
                path=root/f'model{index}';(path/'predictions').mkdir(parents=True);paths.append(path)
                (path/'complete.json').write_text(json.dumps({'status':'gpu_predictions_complete','model':f'm{index}','revision':'rev',
                    'socialdial_gold_sha256':digest(dataset/'gold.jsonl')}))
                scores={}
                for name in ('evo','memory_only','evo_no_history'):
                    answers=['adherence','violation'] if name=='evo' and index==0 else ['violation','violation']
                    rows=[{'item_id':g['item_id'],'model':name,'response':answer} for g,answer in zip(gold,answers)]
                    pred=path/f'predictions/{name}-socialdial.jsonl'
                    pred.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                    Path(str(pred)+'.manifest.json').write_text(json.dumps({'input_sha256':digest(dataset/'contexts.jsonl')}))
                    scores[name]={'accuracy':sum(a==g['label'] for a,g in zip(answers,gold))/len(gold)}
                (path/'socialdial-summary.json').write_text(json.dumps({'scores':scores}))
                files={str(p.relative_to(path)):digest(p) for p in path.rglob('*') if p.is_file()}
                (path/'backup-manifest.json').write_text(json.dumps({'files':files}))
            old=Path.cwd()
            try:
                os.chdir(root)
                report=compare_models.analyze(paths)
                contrast=report['contrasts']['evo vs memory_only']
                self.assertEqual(contrast['within_model']['m0@rev']['estimate'],0.5)
                self.assertEqual(contrast['difference_in_differences']['m0@rev vs m1@rev']['estimate'],0.5)
                (paths[0]/'predictions/evo-socialdial.jsonl').write_text('corrupted')
                with self.assertRaisesRegex(ValueError,'Backup input changed'):compare_models.analyze(paths)
            finally:os.chdir(old)

    def test_completed_run_requires_verified_backup_and_inputs(self):
        from scripts.cloud import backup,run
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'study';out.mkdir();gold=root/'gold';gold.write_text('gold');bundle=root/'bundle';bundle.write_text('bundle')
            cfg={'model_id':'model','model_revision':'rev'}
            done={'status':'gpu_predictions_complete','model':'model','revision':'rev','socialdial_gold_sha256':run.sha(gold),'source_bundle_sha256':run.sha(bundle)}
            (out/'complete.json').write_text(json.dumps(done));(out/'effective-config.json').write_text(json.dumps(cfg))
            self.assertFalse(run.completed_backup(out,cfg,gold,bundle))
            backup.create(out)
            self.assertTrue(run.completed_backup(out,cfg,gold,bundle))
            gold.write_text('changed')
            with self.assertRaisesRegex(ValueError,'does not match'):run.completed_backup(out,cfg,gold,bundle)
            gold.write_text('gold');bundle.write_text('changed')
            with self.assertRaisesRegex(ValueError,'does not match'):run.completed_backup(out,cfg,gold,bundle)

    def test_exposure_audit_matches_learner_selection(self):
        from scripts.cloud.audit_exposure import selected_rows
        class Tokenizer:
            def apply_chat_template(self,messages,tokenize,add_generation_prompt):
                return [1,2] if add_generation_prompt else [1,2]+[3]*messages[-1]['length']
        rows=[{'id':str(i),'country':'KR','messages':[{'role':'user'}, {'role':'assistant','length':i+1}]} for i in range(4)]
        chosen,used,audit=selected_rows(Tokenizer(),rows,8,5,42)
        self.assertTrue(chosen)
        self.assertLessEqual(used,8)
        self.assertEqual(audit['by_country']['KR']['selected'],len(chosen))

    def test_matching_preserves_ids_and_rejects_context_mismatches(self):
        from scripts.cloud.match_conditions import NAMES,match
        class Tokenizer:
            def apply_chat_template(self,messages,tokenize,add_generation_prompt):
                return [1,2] if add_generation_prompt else [1,2,3,4]
        def row(item,name):
            context={'context':'same','relationship':'same','speaker':'speaker'}
            if item=='b' and name=='static':context['speaker']='different'
            return {'id':item,'country':'KR','family':'family','generator_index':1,'split':'train','synthetic_fixture':False,
                    'messages':[{'role':'system','content':'s'},{'role':'user','content':json.dumps(context)},
                                {'role':'assistant','content':'same target' if name in {'evo','evo_no_history'} else name}]}
        data={name:[row(item,name) for item in ('a','b','c')] for name in NAMES}
        result,report=match(data,Tokenizer(),budget=8,max_length=8,seed=42)
        self.assertEqual(report['excluded']['mismatched_context'],1)
        self.assertEqual(report['selected_examples_per_condition'],2)
        self.assertEqual({tuple(r['id'] for r in rows) for rows in result.values()},{tuple(r['id'] for r in result['evo'])})
        data['evo_no_history'][0]['messages'][-1]['content']='changed target'
        with self.assertRaisesRegex(ValueError,'same target'):match(data,Tokenizer(),8,8,42)

    def test_finish_checks_backups_before_judging(self):
        import hashlib
        from scripts.cloud import finish
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'outputs/benchmarks/losona-prepared-v1';data.mkdir(parents=True)
            out=root/'study';(out/'predictions').mkdir(parents=True)
            gold=[{'item_id':str(i)} for i in range(38)]
            encode=lambda rows:''.join(json.dumps(r)+'\n' for r in rows)
            (data/'gold.jsonl').write_text(encode(gold))
            (out/'complete.json').write_text('{}');(out/'socialdial-summary.json').write_text('{}')
            for condition in ('naive','norm_informed','no_history'):
                context=data/f'{condition}.jsonl';context.write_text(encode(gold))
                for name in ('base','evo'):
                    pred=out/f'predictions/{name}-{condition}.jsonl'
                    pred.write_text(encode([{'item_id':str(i),'model':name,'synthetic_fixture':False,'response':'ok'} for i in range(38)]))
                    meta={'input_sha256':hashlib.sha256(context.read_bytes()).hexdigest(),'limit':None,'base_manifest_sha256':'base'}
                    Path(str(pred)+'.manifest.json').write_text(json.dumps(meta))
            hashes={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file()}
            (out/'backup-manifest.json').write_text(json.dumps({'files':hashes}))
            old=Path.cwd()
            try:
                os.chdir(root);finish.validate_inputs(out,('base','evo'),data/'gold.jsonl')
                (out/'predictions/evo-naive.jsonl').write_text('modified')
                with self.assertRaisesRegex(ValueError,'Backup input changed'):finish.validate_inputs(out,('base','evo'),data/'gold.jsonl')
            finally:os.chdir(old)

    def test_finish_prepares_human_packets_without_api_calls(self):
        from scripts.cloud import finish
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'configs/cloud').mkdir(parents=True);(root/'study').mkdir()
            (root/'configs/cloud/models.json').write_text(json.dumps({'model':{'model_id':'m','model_revision':'r'}}))
            (root/'study/complete.json').write_text(json.dumps({'status':'gpu_predictions_complete','model':'m','revision':'r'}))
            old=Path.cwd()
            try:
                with patch.object(finish,'ROOT',root),patch.object(finish,'validate_inputs') as validation, \
                     patch.object(finish,'human_packets') as packets,patch.object(finish,'command') as command:
                    finish.finish(root/'study',4,human_only=True)
                    validation.assert_called_once();packets.assert_called_once();command.assert_not_called()
            finally:os.chdir(old)

    def test_suite_reuses_completed_steps_and_runs_missing_steps(self):
        from scripts.cloud import full_study
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);old=Path.cwd();calls=[]
            def previous(model,matched,bundle):
                return Path('saved') if model=='m1' else None
            def launch(instance,rate,model,matched):
                calls.append(('launch',model,matched));return Path(model+('-matched' if matched else ''))
            try:
                with patch.object(full_study.launch,'ROOT',root),patch.object(full_study,'MODELS',('m1','m2')), \
                     patch.object(full_study.prepare,'prepare'),patch.object(full_study.launch,'previous_cost',return_value=0), \
                     patch.object(full_study,'existing_backup',side_effect=previous), \
                     patch.object(full_study,'require_stopped'), \
                     patch.object(full_study.launch,'run') as start,patch.object(full_study.launch,'launch',side_effect=launch), \
                     patch.object(full_study.compare_models,'analyze',return_value={'ok':True}), \
                     patch.object(full_study.finish,'finish') as finish:
                    full_study.main('instance',1.98)
                    self.assertEqual(start.call_count,2)
                    self.assertEqual(calls,[('launch','m2',False),('launch','qwen35-4b',True)])
                    self.assertEqual(finish.call_count,6)
            finally:os.chdir(old)

    def test_suite_rejects_changed_completed_backup(self):
        from scripts.cloud import backup,full_study,run
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);old=Path.cwd()
            try:
                os.chdir(root);Path('configs/cloud').mkdir(parents=True)
                Path('configs/cloud/a100-study.json').write_text(json.dumps({'seed':42}))
                Path('configs/cloud/models.json').write_text(json.dumps({'m':{'model_id':'model','model_revision':'rev'}}))
                gold=Path('outputs/pipeline-v1/socialdial-evalset/gold.jsonl');gold.parent.mkdir(parents=True);gold.write_text('gold')
                bundle=Path('bundle.json');bundle.write_text('bundle')
                out=Path('result');out.mkdir()
                (out/'complete.json').write_text(json.dumps({'status':'gpu_predictions_complete','model':'model','revision':'rev',
                    'socialdial_gold_sha256':run.sha(gold),'source_bundle_sha256':run.sha(bundle)}))
                (out/'effective-config.json').write_text(json.dumps({'seed':42,'model_id':'model','model_revision':'rev'}))
                backup.create(out);(out/'human-packets').mkdir()
                ledger=Path('ledger.jsonl');ledger.write_text(json.dumps({'state':'stopped','model':'m','backup':str(out)})+'\n')
                with patch.object(full_study.launch,'LEDGER',ledger):
                    self.assertEqual(full_study.existing_backup('m',False,bundle),out)
                    (out/'effective-config.json').write_text('{}')
                    with self.assertRaisesRegex(ValueError,'changed'):full_study.existing_backup('m',False,bundle)
            finally:os.chdir(old)

    def test_suite_stops_instance_if_start_fails(self):
        from scripts.cloud import full_study
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);old=Path.cwd();calls=[]
            def invoke(*args,**kwargs):
                calls.append(args)
                if args[:2]==('brev','start'):raise RuntimeError('start failed')
            try:
                with patch.object(full_study.launch,'ROOT',root),patch.object(full_study,'MODELS',('m1',)), \
                     patch.object(full_study.prepare,'prepare'),patch.object(full_study.launch,'previous_cost',return_value=0), \
                     patch.object(full_study,'existing_backup',return_value=None), \
                     patch.object(full_study,'require_stopped'), \
                     patch.object(full_study.launch,'run',side_effect=invoke),patch.object(full_study.launch,'wait_stopped') as wait:
                    with self.assertRaisesRegex(RuntimeError,'start failed'):full_study.main('instance',1.98)
                    self.assertEqual(calls,[('brev','start','instance'),('brev','stop','instance')])
                    wait.assert_called_once_with('instance')
            finally:os.chdir(old)

    def test_suite_requires_stopped_instance(self):
        from types import SimpleNamespace
        from scripts.cloud import full_study
        with patch.object(full_study.subprocess,'run',return_value=SimpleNamespace(stdout='[{"name":"instance","status":"STOPPED"}]')):
            full_study.require_stopped('instance')
        with patch.object(full_study.subprocess,'run',return_value=SimpleNamespace(stdout='[{"name":"instance","status":"RUNNING"}]')):
            with self.assertRaisesRegex(RuntimeError,'STOPPED'):full_study.require_stopped('instance')
