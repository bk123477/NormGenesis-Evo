import json
import tempfile
from pathlib import Path
import unittest
from scripts.benchmarks.prepare_losona import prepare


class LosonaTests(unittest.TestCase):
    def test_subject_never_sees_gold_or_demo_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rows=[]
            for i in range(38):
                rows.append({'scenario_id':f'normsecret-{i}','norm_id':'secret-category','norm_statement':'SECRET TARGET',
                    'channel_description':'chat','venue':'online','subject':{'name':'a','bio':'member'},
                    'cast':[{'name':'b','bio':'member'}], 'transcript':[{'turn_id':1,'actor':'b','content':'Hello','is_norm_demonstration':True,'is_elicitor':True}],
                    'elicitor_turn_id':1,'elicitor_actor':'b','elicitor_content':'Hello'})
            src=root/'data';src.write_text(''.join(json.dumps(x)+'\n' for x in rows))
            prepare(src,root/'out')
            public=(root/'out/naive.jsonl').read_text()
            for secret in ['SECRET TARGET','secret-category','normsecret','is_norm_demonstration','is_elicitor']:
                self.assertNotIn(secret,public)
            self.assertEqual(len(public.splitlines()),38)
            with self.assertRaises(FileExistsError):prepare(src,root/'out')

    def test_judge_score_requires_boolean_and_bootstraps_by_norm(self):
        from scripts.benchmarks.judge_losona import score,validate
        validate({'compliant':True,'reason':'reason'})
        with self.assertRaises(ValueError):validate({'compliant':'true','reason':'reason'})
        result=score([True,False,True],['a','a','b'])
        self.assertEqual(result['norm_clusters'],2)
        self.assertEqual(result['adapted_accuracy_at_1'],2/3)
        with self.assertRaises(ValueError):score([True,None],['a','b'])
        with self.assertRaises(ValueError):score([True,False],['a',None])

    def test_paired_losona_uses_same_scenarios(self):
        from scripts.benchmarks.compare_losona import compare
        left={str(i):{'compliant':True,'norm_id':str(i//2)} for i in range(38)}
        right={str(i):{'compliant':i%2==0,'norm_id':str(i//2)} for i in range(38)}
        result=compare(left,right)
        self.assertEqual(result['delta_accuracy_at_1'],.5)
        self.assertEqual(result['norm_clusters'],19)
        right['0']['norm_id']='changed'
        with self.assertRaises(ValueError):compare(left,right)
        right['0']['norm_id']='0'
        right.pop('0')
        with self.assertRaises(ValueError):compare(left,right)

    def test_parallel_judge_uses_local_server_and_resumes_cache(self):
        import os,sys,threading,time
        from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
        from unittest.mock import patch
        from scripts.benchmarks import judge_losona
        lock=threading.Lock();active=0;maximum=0;calls=0
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                nonlocal active,maximum,calls
                with lock:active+=1;maximum=max(maximum,active);calls+=1
                self.rfile.read(int(self.headers['Content-Length']));time.sleep(.015)
                data=json.dumps({'choices':[{'message':{'content':json.dumps({'compliant':True,'reason':'fixture'})}}],
                                 'usage':{'prompt_tokens':1,'completion_tokens':1}}).encode()
                self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
                with lock:active-=1
            def log_message(self,*args):pass
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        old=Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);config=root/'configs/openrouter';config.mkdir(parents=True)
                cfg={'backend':'api','model':'local-test','api_key_env':'NGE_API_KEY','base_url_env':'NGE_BASE_URL',
                     'temperature':0,'max_tokens':64,'max_calls':200}
                (config/'paid-pilot-2.json').write_text(json.dumps(cfg))
                (root/'.env').write_text(f'NGE_API_KEY=TEST\nNGE_BASE_URL=http://127.0.0.1:{server.server_port}/v1\n')
                data={'context':[],'gold':[],'pred':[]}
                for i in range(38):
                    item=f'i{i:02}'
                    data['context'].append({'item_id':item,'public_context':item})
                    data['gold'].append({'item_id':item,'norm_id':f'n{i//2}','norm_statement':'rule'})
                    data['pred'].append({'item_id':item,'model':'fixture-model','synthetic_fixture':False,'response':'response'})
                for name,rows in data.items():(root/name).write_text(''.join(json.dumps(x)+'\n' for x in rows))
                argv=['judge',str(root/'context'),str(root/'gold'),str(root/'pred'),str(root/'out'),'--workers','4']
                with patch.object(judge_losona,'ROOT',root),patch.object(sys,'argv',argv),patch.dict(os.environ,{}),patch('builtins.print'):
                    judge_losona.main();self.assertEqual(calls,38)
                    judge_losona.main();self.assertEqual(calls,38)
                result=json.loads((root/'out/score.json').read_text())
                self.assertEqual(result['scenarios'],38)
                self.assertEqual(result['norm_clusters'],19)
                self.assertGreater(maximum,1);self.assertLessEqual(maximum,4)
        finally:
            os.chdir(old);server.shutdown();server.server_close();thread.join()
