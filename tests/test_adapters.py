import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch
from normgenesis.backend import Backend
from normgenesis.core import connect, load_config
from scripts.train_sft import select_examples


class AdapterTests(unittest.TestCase):
    def test_api_contract_cache_and_persisted_budget(self):
        received = []
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'choices':[{'message':{'content':'{"ok":true}'}}],
                    'usage':{'prompt_tokens':3,'completion_tokens':2}}).encode())
            def log_message(self, *args):
                pass
        server = HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'NGE_BASE_URL':f'http://127.0.0.1:{server.server_port}/v1','NGE_API_KEY':'TEST_SECRET'}):
                c = load_config(Path(__file__).resolve().parents[1] / 'configs/smoke.json')
                c.update(backend='api', max_calls=1)
                db = connect(Path(tmp) / 'run.sqlite')
                b = Backend(c, db)
                self.assertEqual(b.call('turn', {'id':1}, 'return JSON'), {'ok':True})
                self.assertEqual(b.call('turn', {'id':1}, 'return JSON'), {'ok':True})
                self.assertEqual(len(received), 1)
                self.assertEqual(received[0]['response_format'], {'type':'json_object'})
                again = Backend(c, db)
                with self.assertRaises(RuntimeError):
                    again.call('turn', {'id':2}, 'return JSON')
                stored = str(db.execute('SELECT request,response,usage FROM calls').fetchall())
                self.assertNotIn('TEST_SECRET', stored)
                self.assertEqual(db.execute('SELECT count(*) FROM raw_responses').fetchone()[0], 1)
                db.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_prediction_fixture_requires_explicit_flag(self):
        from scripts.predict import validate_test_rows
        rows=[{'item_id':'x','split':'test','synthetic_fixture':True}]
        with self.assertRaises(ValueError): validate_test_rows(rows)
        validate_test_rows(rows, allow_mock=True)
        with self.assertRaises(ValueError): validate_test_rows(rows+rows, allow_mock=True)

    def test_prediction_checkpoint_refuses_changed_inputs(self):
        from scripts.predict import checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);model=root/'model';model.mkdir()
            (model/'config.json').write_text('{}');(model/'model.safetensors').write_bytes(b'weights')
            (model/'tokenizer.json').write_text('{}');(model/'tokenizer_config.json').write_text('{}')
            data=root/'test.jsonl';data.write_text('one');out=root/'pred.jsonl'
            rows=[{'item_id':'a'},{'item_id':'b'}]
            self.assertEqual(checkpoint(model,data,out,rows,8),set())
            out.write_text(json.dumps({'item_id':'a'})+'\n')
            self.assertEqual(checkpoint(model,data,out,rows,8),{'a'})
            with out.open('a') as f:f.write('{"item_id":"b"')
            self.assertEqual(checkpoint(model,data,out,rows,8),{'a'})
            self.assertEqual(len(list(root.glob('pred.jsonl.incomplete.*'))),1)
            self.assertTrue(out.read_text().endswith('\n'))
            (model/'tokenizer_config.json').write_text('{"changed":true}')
            with self.assertRaises(ValueError):checkpoint(model,data,out,rows,8)
            (model/'tokenizer_config.json').write_text('{}')
            data.write_text('changed')
            with self.assertRaises(ValueError):checkpoint(model,data,out,rows,8)

    def test_training_prefix_mask_and_budget(self):
        class Tokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return [1,2,3] if add_generation_prompt else [1,2,3,4,5]
        raw = [{'messages':[{'role':'user','content':'x'}, {'role':'assistant','content':'y'}]}]*3
        rows, used = select_examples(Tokenizer(), raw, 10, 5, 42)
        self.assertEqual(used, 10)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['labels'], [-100,-100,-100,4,5])
        with self.assertRaises(ValueError):
            select_examples(Tokenizer(), raw, 4, 5, 42)
        class BadTokenizer(Tokenizer):
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return [7] if add_generation_prompt else [1,2]
        with self.assertRaises(ValueError):
            select_examples(BadTokenizer(), raw, 10, 5, 42)

    def test_training_selection_audits_country_and_ids(self):
        class Tokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return [1,2] if add_generation_prompt else [1,2,3,4]
        raw=[{'id':str(i),'country':'KR' if i<2 else 'US',
              'messages':[{'role':'user','content':'x'},{'role':'assistant','content':'y'}]} for i in range(4)]
        audit={}
        rows, used=select_examples(Tokenizer(),raw,8,5,42,audit)
        self.assertEqual((len(rows),used),(2,8))
        self.assertEqual(sum(x.get('selected',0) for x in audit['by_country'].values()),2)
        self.assertEqual(sum(x.get('over_token_budget',0) for x in audit['by_country'].values()),2)
        self.assertEqual(len(audit['selected_ids_sha256']),64)
        raw[0]['id']=raw[1]['id']='duplicate'
        with self.assertRaises(ValueError):select_examples(Tokenizer(),raw,16,5,42,{})

    def test_training_resume_preserves_and_skips_incomplete_checkpoint(self):
        from scripts.train_sft import training_manifest,last_complete_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=root/'base';base.mkdir();data=root/'data';data.write_text('data')
            for name in ('model.safetensors','config.json','tokenizer.json','tokenizer_config.json'):(base/name).write_text(name)
            output=root/'model';training_manifest(data,base,output,{'seed':42},{'torch':'test'})
            training_manifest(data,base,output,{'seed':42},{'torch':'test'})
            good=output/'checkpoint-10';good.mkdir()
            for name in ('model.safetensors','config.json','training_args.bin','optimizer.pt','scheduler.pt','rng_state.pth'):(good/name).write_text('data')
            (good/'trainer_state.json').write_text('{"global_step":10}')
            incomplete=output/'checkpoint-20';incomplete.mkdir();(incomplete/'trainer_state.json').write_text('{}')
            self.assertEqual(Path(last_complete_checkpoint(output)),good)
            self.assertEqual(len(list(output.glob('checkpoint-20.incomplete.*'))),1)
            data.write_text('changed')
            with self.assertRaises(ValueError):training_manifest(data,base,output,{'seed':42},{'torch':'test'})
