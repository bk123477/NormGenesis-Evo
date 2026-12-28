"""Keep one model loaded while processing sequential, isolated world requests."""
import argparse
import contextlib
import importlib.util
import json
from pathlib import Path
import select
import signal
import subprocess
import sys
import traceback
from scripts.cloud.run import sha

FORMAT_VERSION='0.2.8'


def json_constraint(local):
    import xgrammar as xgr
    from xgrammar.contrib.hf import LogitsProcessor
    schema={'type':'object','properties':{'utterance':{'type':'string','minLength':1,'maxLength':512},
        'acceptance':{'type':'number','minimum':0,'maximum':1},'expected_others':{'type':'number','minimum':0,'maximum':1}},
        'required':['utterance','acceptance','expected_others'],'additionalProperties':False}
    if not hasattr(local,'_world_json_grammar'):
        vocab_size=local.model.get_output_embeddings().weight.shape[0]
        info=xgr.TokenizerInfo.from_huggingface(local.tokenizer,vocab_size=vocab_size)
        local._world_json_grammar=xgr.GrammarCompiler(info).compile_json_schema(json.dumps(schema))
    return LogitsProcessor(local._world_json_grammar)


def extract_response(text,module):
    candidates=[];decoder=json.JSONDecoder()
    for i,char in enumerate(text):
        if char!='{':continue
        try:
            value,_=decoder.raw_decode(text[i:]);module.validate(value)
        except (ValueError,TypeError,AttributeError):continue
        candidates.append(value)
    if len(candidates)==1:return candidates[0]
    if candidates:raise ValueError('Expected exactly one valid world response object')
    remaining=text.strip();merged={};fields={'utterance','acceptance','expected_others'}
    while remaining:
        value,end=decoder.raw_decode(remaining)
        if not isinstance(value,dict) or not value or not set(value)<=fields or set(value)&set(merged):
            raise ValueError('Ambiguous or unexpected split JSON fields')
        merged.update(value);remaining=remaining[end:].lstrip()
    if set(merged)!=fields:raise ValueError('Incomplete split JSON fields')
    module.validate(merged)
    return merged


class RetryingModel:
    """Keep original prompts/greedy decoding; log bounded format recovery."""
    def __init__(self,local,module):self.local=local;self.module=module;self.output=None

    def __call__(self,payload,seed):
        import hashlib
        payload_hash=hashlib.sha256(self.module.canonical(payload).encode()).hexdigest()
        log=Path(self.output)/'generation-attempts.jsonl';original_failed=False;schema_failed=False
        if log.exists():
            for line in reversed(log.read_text().splitlines()):
                try:record=json.loads(line)
                except ValueError:continue
                if record.get('payload_sha256')!=payload_hash or record.get('seed')!=seed or not isinstance(record.get('raw'),str):continue
                try:result=extract_response(record['raw'],self.module)
                except (ValueError,TypeError):
                    if record.get('prompt_variant','original')=='original':original_failed=True
                    if record.get('prompt_variant')=='schema_reminder' and not record.get('constrained_json'):schema_failed=True
                    continue
                self.record(payload,seed,record['max_new_tokens'],{'raw':record['raw'],'tokens':record['tokens'],
                    'reused_prompt_variant':record.get('prompt_variant','original')},'recovered_cached',None)
                print(f'[JSON 복구] actor={payload.get("actor")}: 저장된 응답 재사용',file=sys.stderr,flush=True)
                return result
        original=self.local.model.generate
        for attempt,(limit,constrained) in enumerate(((256,False),(512,False),(1024,True),(2048,True))):
            if attempt==0 and original_failed:continue
            if attempt==1 and schema_failed:continue
            captured={}
            def generate(**kwargs):
                kwargs['max_new_tokens']=limit
                if constrained:kwargs['logits_processor']=[json_constraint(self.local)]
                result=original(**kwargs)
                tokens=result[0,kwargs['input_ids'].shape[1]:]
                captured.update(raw=self.local.tokenizer.decode(tokens,skip_special_tokens=True).strip(),tokens=int(tokens.shape[0]))
                return result
            self.local.model.generate=generate
            try:
                generation_payload=payload if attempt==0 else {**payload,'response_format_requirement':{
                    'instruction':'Generate a new response to the situation. Return exactly ONE valid JSON object with all three named fields. Use double quoted keys, no bare values, no prose or additional objects.',
                    'required_fields':{'utterance':'nonempty string','acceptance':'number from 0 to 1','expected_others':'number from 0 to 1'},
                    'additional_fields':False}}
                captured.update(effective_payload_sha256=hashlib.sha256(self.module.canonical(generation_payload).encode()).hexdigest(),
                                constrained_json=constrained,xgrammar_version=FORMAT_VERSION if constrained else None)
                try:result=self.local(generation_payload,seed);status='valid'
                except ValueError as exc:
                    if 'raw' not in captured:raise
                    try:result=extract_response(captured['raw'],self.module);status='extracted'
                    except ValueError:
                        self.record(payload,seed,limit,captured,'invalid',str(exc),attempt)
                        print(f'[JSON 재시도] actor={payload.get("actor")} seed={seed} max_tokens={limit}: 형식 검증 실패',file=sys.stderr,flush=True)
                        continue
                self.record(payload,seed,limit,captured,status,None,attempt)
                return result
            finally:self.local.model.generate=original
        raise ValueError(f'Invalid world response after constrained recovery: actor={payload.get("actor")}, seed={seed}; attempts in {log}; checkpoint retained')

    def record(self,payload,seed,limit,captured,status,error,attempt=None):
        import hashlib
        record={'payload_sha256':hashlib.sha256(self.module.canonical(payload).encode()).hexdigest(),
                'seed':seed,'max_new_tokens':limit,'status':status,'error':error,'parser_revision':2,
                'generator_revision':4,'format_attempt':attempt,
                'prompt_variant':'cached' if status=='recovered_cached' else 'schema_reminder' if attempt else 'original',**captured}
        with (Path(self.output)/'generation-attempts.jsonl').open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush()


def serve(stream,output,world_module,model,base_hash):
    for line in stream:
        request=json.loads(line)
        config={**request['config'],'model_manifest_sha256':base_hash}
        if isinstance(model,RetryingModel):
            root=Path(request['output']);root.mkdir(parents=True,exist_ok=True);model.output=root
            policy={'token_limits':[256,512,1024,2048],'decode':'greedy; JSON token constraints on final two attempts','xgrammar_version':FORMAT_VERSION,'prompt':'original then explicit JSON schema reminder','format_recovery':'unique validated object or complete disjoint split fields','parser_revision':2,'generator_revision':4,
                    'resumed_legacy_checkpoint':(root/'world.sqlite').exists()}
            policy_path=root/'generation-policy-v4.json'
            if policy_path.exists():
                previous_policy=json.loads(policy_path.read_text())
                if {k:v for k,v in previous_policy.items() if k!='resumed_legacy_checkpoint'}!={k:v for k,v in policy.items() if k!='resumed_legacy_checkpoint'}:raise ValueError('Generation recovery policy changed')
            else:policy_path.write_text(json.dumps(policy,indent=2)+'\n')
        def expired(*_):raise TimeoutError('World generation timed out; checkpoint retained')
        previous=signal.signal(signal.SIGALRM,expired);signal.alarm(1800)
        try:
            with contextlib.redirect_stdout(sys.stderr):world_module.run_world(config,request['output'],model)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            output.write(json.dumps({'status':'error','error_type':type(exc).__name__,'message':str(exc),'output':request['output']})+'\n');output.flush()
            return
        finally:signal.alarm(0);signal.signal(signal.SIGALRM,previous)
        output.write(json.dumps({'status':'complete','output':request['output']})+'\n');output.flush()


class Resident:
    def __init__(self,instance,model,base_hash,worker,remote):
        old='/home/ubuntu/workspace/nge-evo/nge-bundle-v1'
        python=f'{old}/.cloud-venv/bin/python'
        command=(f'cd {remote} && ({python} -c \'import importlib.metadata as m; assert m.version("xgrammar")=="{FORMAT_VERSION}"\' '
                 f'2>/dev/null || {python} -m pip install --disable-pip-version-check xgrammar=={FORMAT_VERSION} >&2) && '
                 f'PYTHONPATH={old} timeout 86400 {python} -u {worker} '
                 f'--base {old}/outputs/cloud-model/{model} --base-hash {base_hash} --world scripts/review_upgrade/world.py')
        self.process=subprocess.Popen(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=30',instance,command],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        try:self.receive(600,'ready')
        except BaseException:self.close();raise

    def receive(self,timeout,status):
        if not select.select([self.process.stdout],[],[],timeout)[0]:raise TimeoutError('Resident GPU worker timed out; checkpoint retained')
        line=self.process.stdout.readline()
        try:result=json.loads(line)
        except ValueError:raise RuntimeError('Resident GPU worker disconnected; checkpoint retained') from None
        if result.get('status')=='error':raise RuntimeError(f'GPU world failed: {result.get("error_type")}: {result.get("message")}; checkpoint retained')
        if result.get('status')!=status:raise RuntimeError('Unexpected resident worker response')
        return result

    def run(self,config,output,timeout):
        self.process.stdin.write(json.dumps({'config':config,'output':output},ensure_ascii=False)+'\n');self.process.stdin.flush()
        result=self.receive(timeout+150,'complete')
        if result['output']!=output:raise RuntimeError('Worker completed a different world')

    def close(self):
        if self.process.stdin and not self.process.stdin.closed:
            try:self.process.stdin.close()
            except OSError:pass
        try:self.process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--base-hash',required=True);p.add_argument('--world',required=True);a=p.parse_args()
    base=Path(a.base);manifest=base/'nge-model-manifest.json'
    if sha(manifest)!=a.base_hash:raise ValueError('Base fingerprint mismatch')
    for name,digest in json.loads(manifest.read_text())['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(base/name)!=digest:raise ValueError('Base weights changed')
    spec=importlib.util.spec_from_file_location('resident_world',a.world);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with contextlib.redirect_stdout(sys.stderr):model=RetryingModel(module.LocalModel(a.base),module)
    print(json.dumps({'status':'ready'}),flush=True)
    serve(sys.stdin,sys.stdout,module,model,a.base_hash)
