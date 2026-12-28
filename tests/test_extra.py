import json
import io
import os
import subprocess
import sys
import types
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout


class ExtraTests(unittest.TestCase):
    def test_exaone_loads_with_nf4_quantization(self):
        from scripts.extra.learner import load_base
        from unittest.mock import Mock
        loader=Mock(return_value='model')
        torch=types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda:True),bfloat16='bf16')
        quant=Mock(return_value='nf4-config')
        transformers=types.SimpleNamespace(AutoModelForImageTextToText=types.SimpleNamespace(from_pretrained=loader),BitsAndBytesConfig=quant)
        with patch.dict(sys.modules,{'torch':torch,'transformers':transformers}):
            self.assertEqual(load_base('outputs/extra-model/exaone45-33b'),'model')
        self.assertEqual(loader.call_args.kwargs['quantization_config'],'nf4-config')
        self.assertEqual(quant.call_args.kwargs['bnb_4bit_quant_type'],'nf4')
        self.assertTrue(loader.call_args.kwargs['local_files_only'])

    def test_header_preflight_installs_only_when_missing(self):
        from scripts.extra import suite
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); bin_dir=root/'bin'; bin_dir.mkdir(); include=root/'include'; include.mkdir()
            python=bin_dir/'python3'
            python.write_text(f'#!/bin/sh\ncase "$2" in *sysconfig*) echo "{include}";; *) echo 3.10;; esac\n')
            python.chmod(0o755)
            sudo=bin_dir/'sudo'
            sudo.write_text(f'#!/bin/sh\necho "$*" >> "{root}/calls"\ncase "$*" in *install*) touch "{include}/Python.h";; esac\n')
            sudo.chmod(0o755)
            with patch.object(suite,'REMOTE',str(root)), patch.object(suite,'model_storage_command',return_value=':'):
                command=suite.remote_command(1.98,.5,'gemma4-12b',True).split(' && bash scripts/extra/bootstrap.sh')[0]
            env={**os.environ,'PATH':f'{bin_dir}:{os.environ["PATH"]}'}
            subprocess.run(['/bin/bash','-c',command],env=env,check=True)
            subprocess.run(['/bin/bash','-c',command],env=env,check=True)
            self.assertEqual((root/'calls').read_text().splitlines(),['-n apt-get update','-n apt-get install -y python3.10-dev'])

    def test_model_storage_preserves_v1_link_and_reuses_gemma(self):
        from scripts.extra import suite
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve(); old=root/'nge-extra-v1/outputs/extra-model'; (old/'gemma4-12b').mkdir(parents=True)
            current=root/'nge-extra-v3'; (current/'outputs').mkdir(parents=True)
            (current/'outputs/extra-model').symlink_to('../../nge-extra-v1/outputs/extra-model')
            data=root/'data'; (data/'nge-extra-v3-model').mkdir(parents=True)
            bindir=root/'bin';bindir.mkdir(); finder=bindir/'findmnt'
            finder.write_text(f'#!/bin/sh\necho "{data}"\n');finder.chmod(0o755)
            env={**os.environ,'PATH':f'{bindir}:{os.environ["PATH"]}'}
            command=suite.model_storage_command().replace('/data',str(data))
            for _ in range(2):subprocess.run(['/bin/bash','-c',command],cwd=current,env=env,check=True)
            self.assertEqual((current/'outputs/extra-model').resolve(),data/'nge-extra-v3-model')
            self.assertEqual((data/'nge-extra-v3-model/gemma4-12b').resolve(),old/'gemma4-12b')
            self.assertTrue((current/'outputs/extra-model.v1-preserved-link').is_symlink())

    def test_stop_retries_transient_failure_and_checks_status(self):
        from scripts.extra import suite
        with patch.object(suite.launch,'run',side_effect=[subprocess.CalledProcessError(1,'brev'),None]) as run, \
             patch.object(suite.launch,'wait_stopped') as wait, patch.object(suite.time,'sleep'):
            suite.stop_instance('instance')
            self.assertEqual(run.call_count,2)
            wait.assert_called_once_with('instance')

    def test_stop_confirms_even_if_all_stop_commands_fail(self):
        from scripts.extra import suite
        with patch.object(suite.launch,'run',side_effect=subprocess.CalledProcessError(1,'brev')) as run, \
             patch.object(suite.launch,'wait_stopped') as wait, patch.object(suite.time,'sleep'):
            suite.stop_instance('instance')
            self.assertEqual(run.call_count,3)
            wait.assert_called_once_with('instance')

    def test_suite_displays_all_stages_on_restart(self):
        from scripts.extra import suite
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); output=io.StringIO(); old=Path.cwd()
            try:
                with patch.object(suite,'ROOT',root), patch.object(suite,'stage'), \
                     patch.object(suite.launch,'previous_cost',return_value=0), \
                     patch.object(suite,'execute',side_effect=lambda *args: root / args[2]), \
                     patch.object(suite.full_study,'existing_backup',return_value=root/'existing'), \
                     patch.object(suite.compare_models,'analyze',return_value={}), \
                     patch.object(suite.finish,'finish'), patch.object(suite,'report_results',return_value='report'), \
                     redirect_stdout(output):
                    suite.main('instance',1.98)
                    suite.main('instance',1.98)
            finally:
                os.chdir(old)
            for i in range(1,12):
                self.assertEqual(output.getvalue().count(f'[전체 단계 {i}/11]'),2)

    def test_missing_original_results_fail_before_gpu_start(self):
        from scripts.extra import suite
        with tempfile.TemporaryDirectory() as tmp:
            old=Path.cwd()
            try:
                with patch.object(suite,'ROOT',Path(tmp)), patch.object(suite,'stage'), \
                     patch.object(suite.launch,'previous_cost',return_value=0), \
                     patch.object(suite.full_study,'existing_backup',return_value=None), \
                     patch.object(suite,'execute') as execute:
                    with self.assertRaisesRegex(ValueError,'기존 네 모델'):
                        suite.main('instance',1.98)
                    execute.assert_not_called()
            finally:
                os.chdir(old)

    def test_gemma_training_prefix_matches_generation_prefix(self):
        from scripts.extra.learner import TokenizerView
        class Fake:
            name_or_path='google--gemma-4-12B-it'
            def apply_chat_template(self,messages,**kwargs):
                if kwargs.get('add_generation_prompt'):
                    return list('prompt<|turn>model\n<|channel>thought\n<channel|>')
                return 'prompt<|turn>model\nanswer<turn|>'
            def __call__(self,text,**kwargs):return {'input_ids':list(text)}
        t=TokenizerView(Fake());messages=[{'role':'user'},{'role':'assistant'}]
        prefix=t.apply_chat_template(messages[:-1],tokenize=True,add_generation_prompt=True)
        full=t.apply_chat_template(messages,tokenize=True,add_generation_prompt=False)
        self.assertEqual(full[:len(prefix)],prefix)

    def test_extra_bundle_preserves_original_and_detects_changes(self):
        from scripts.extra import suite
        from scripts.cloud.run import sha
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);original=root/'original';original.mkdir();(original/'data').write_text('original')
            (original/'bundle-manifest.json').write_text(json.dumps({'files':{'data':sha(original/'data')}}))
            (root/'extra').write_text('extra')
            old=Path.cwd()
            try:
                os.chdir(root)
                with patch.object(suite,'ORIGINAL',original),patch.object(suite,'STAGE',root/'staged'),patch.object(suite,'EXTRA',('extra',)):
                    suite.stage();suite.stage()
                    self.assertEqual((original/'data').read_text(),'original')
                    cache=root/'staged/scripts/extra/__pycache__/worker.cpython-312.pyc'
                    cache.parent.mkdir(parents=True);cache.write_bytes(b'cache')
                    suite.stage()
                    self.assertFalse(cache.exists())
                    self.assertEqual(next(root.glob('staged-cache-*/scripts/extra/__pycache__/*.pyc')).read_bytes(),b'cache')
                    (root/'staged/unexpected').write_text('not a cache')
                    with self.assertRaisesRegex(ValueError,'changed'):suite.stage()
                    (root/'staged/unexpected').unlink()
                    (root/'extra').write_text('changed')
                    with self.assertRaisesRegex(ValueError,'changed'):suite.stage()
            finally:os.chdir(old)

    def test_extra_failure_requests_stop_and_records_it(self):
        from scripts.extra import suite
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ledger=root/'ledger';calls=[]
            def invoke(*args,**kwargs):
                calls.append(args)
                if args[:2]==('brev','refresh'):raise RuntimeError('simulated failure')
            with patch.object(suite,'existing',return_value=None),patch.object(suite.launch,'LEDGER',ledger), \
                 patch.object(suite.launch,'previous_cost',return_value=0),patch.object(suite.full_study,'require_stopped'), \
                 patch.object(suite.launch,'run',side_effect=invoke),patch.object(suite.launch,'wait_stopped') as wait:
                with self.assertRaisesRegex(RuntimeError,'simulated failure'):suite.execute('instance',1.98,'gemma4-12b',True)
                self.assertIn(('brev','stop','instance'),calls)
                wait.assert_called_once_with('instance')
                self.assertEqual(json.loads(ledger.read_text())['state'],'stopped')
