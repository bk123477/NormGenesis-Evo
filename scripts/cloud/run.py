"""Run only the GPU learner portion of the study, with a bounded compute window."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[2]
CFG=Path('configs/cloud/a100-study.json')
OUT=Path('outputs/cloud-study-v1')
BASE=Path('outputs/cloud-model/qwen35-4b')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def verify_bundle():
    manifest=json.loads(Path('bundle-manifest.json').read_text())['files']
    for name,expected in manifest.items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or not path.is_file() or sha(path)!=expected:
            raise ValueError(f'Bundle input changed: {name}')


def gpu_preflight():
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no model has been trained')
    props=torch.cuda.get_device_properties(0)
    if 'A100' not in props.name.upper() or props.total_memory < 39*1024**3:
        raise RuntimeError('A100 with at least 40 GiB VRAM is required')
    return {'gpu':props.name,'vram_bytes':props.total_memory,'torch':torch.__version__}


def run_command(args,deadline):
    remaining=deadline-time.monotonic()
    if remaining<=0:raise TimeoutError('Compute window exhausted; instance billing continues until stopped')
    print('실행:',*map(str,args),flush=True)
    subprocess.run([sys.executable,*map(str,args)],check=True,timeout=remaining)


def download(base,cfg,deadline):
    base.mkdir(parents=True,exist_ok=True);marker=base/'nge-model-manifest.json'
    if marker.exists():
        m=json.loads(marker.read_text())
        if m['model_id']!=cfg['model_id'] or m['revision']!=cfg['model_revision']:raise ValueError('Model revision changed')
        if any(not (base/n).is_file() or sha(base/n)!=v for n,v in m['files'].items()):raise ValueError('Downloaded model changed')
        return
    code='from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id=sys.argv[1],revision=sys.argv[2],local_dir=sys.argv[3])'
    for attempt in range(3):
        try:
            run_command(['-c',code,cfg['model_id'],cfg['model_revision'],str(base)],deadline)
            break
        except subprocess.CalledProcessError:
            if attempt==2:raise
            delay=min(10*(attempt+1),max(0,deadline-time.monotonic()))
            print(f'Model download failed; retrying in {delay:.0f}s (partial files are kept).',flush=True)
            time.sleep(delay)
    weights=sorted(base.glob('*.safetensors'))
    files=weights+[base/'config.json',base/'tokenizer.json',base/'tokenizer_config.json']
    if not weights or not all(x.is_file() for x in files):raise FileNotFoundError('Incomplete model download')
    for name in ('generation_config.json','chat_template.jinja','merges.txt','vocab.json'):
        if (base/name).is_file():files.append(base/name)
    marker.write_text(json.dumps({'model_id':cfg['model_id'],'revision':cfg['model_revision'],
        'files':{x.name:sha(x) for x in files}},indent=2)+'\n')


def prepare_data(base,cfg):
    from transformers import AutoTokenizer
    from scripts.cloud.learner import TokenizerView,read
    from scripts.match_training_views import pair
    from scripts.prepare_context_free import prepare
    source=Path('outputs/pipeline-v1/data');dest=OUT/'data'
    fingerprint={'full':sha(source/'evo.full.jsonl'),'no_history':sha(source/'evo.no_history.jsonl'),
                 'config':hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),'tokenizer':sha(base/'tokenizer.json'),'code':sha(__file__)}
    marker=dest/'selection-manifest.json'
    if marker.exists():
        if json.loads(marker.read_text())!=fingerprint:raise ValueError('Selection inputs changed')
        if any(not (dest/f).is_file() for f in ('evo.jsonl','evo_no_history.jsonl','evo_context_free.jsonl','selection.json')):
            raise ValueError('Selection output is incomplete')
        return
    if dest.exists():dest.rename(dest.with_name(dest.name+'.incomplete.'+uuid.uuid4().hex))
    dest.mkdir(parents=True)
    tokenizer=TokenizerView(AutoTokenizer.from_pretrained(base,local_files_only=True))
    a,b,report=pair(read(source/'evo.full.jsonl'),read(source/'evo.no_history.jsonl'),tokenizer,
                    cfg['token_budget'],cfg['max_length'],cfg['seed'])
    for filename,rows in [('evo.jsonl',a),('evo_no_history.jsonl',b)]:
        (dest/filename).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    prepare(source/'evo.full.jsonl',dest/'evo_context_free.jsonl')
    (dest/'selection.json').write_text(json.dumps(report,indent=2)+'\n')
    marker.write_text(json.dumps(fingerprint,indent=2)+'\n')


def completed_backup(out,cfg,gold,bundle=Path('bundle-manifest.json')):
    if not (out/'complete.json').is_file() or not (out/'backup-manifest.json').is_file():return False
    from scripts.cloud.backup import verify
    verify(out)
    done=json.loads((out/'complete.json').read_text())
    if (done.get('status')!='gpu_predictions_complete' or done.get('model')!=cfg['model_id'] or
        done.get('revision')!=cfg['model_revision'] or done.get('socialdial_gold_sha256')!=sha(gold) or
        done.get('source_bundle_sha256')!=sha(bundle) or
        json.loads((out/'effective-config.json').read_text())!=cfg):
        raise ValueError('Completed backup does not match current study inputs')
    return True


def main(hourly,runtime_hours,pilot=False,model='qwen35-4b'):
    global OUT,BASE
    os.chdir(ROOT);cfg=json.loads(CFG.read_text());verify_bundle()
    models=json.loads(Path('configs/cloud/models.json').read_text())
    if model not in models:raise ValueError('Unknown model')
    cfg.update(models[model])
    if model!='qwen35-4b':
        BASE=Path(f'outputs/cloud-model/{model}')
        OUT=Path(f'outputs/cloud-study-{model}-v1')
    if pilot:
        OUT=Path('outputs/cloud-pilot-v1' if model=='qwen35-4b' else f'outputs/cloud-pilot-{model}-v1');cfg['token_budget']=1000
    if not math.isfinite(hourly) or not math.isfinite(runtime_hours) or hourly<=0 or not 0<runtime_hours<=cfg['max_runtime_hours'] or hourly*runtime_hours*1600>40000:
        raise ValueError('Displayed hourly rate exceeds the 40,000 KRW compute planning allowance; review the instance and runtime')
    gpu=gpu_preflight();OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.run.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('GPU study is already running') from None
        if not pilot and completed_backup(OUT,cfg,Path('outputs/pipeline-v1/socialdial-evalset/gold.jsonl')):
            print('완료된 백업 검증됨: 이 모델의 학습과 추론을 다시 실행하지 않습니다.',flush=True)
            return
        deadline=time.monotonic()+runtime_hours*3600
        download(BASE,cfg,deadline);prepare_data(BASE,cfg)
        effective=OUT/'effective-config.json'
        if effective.exists() and json.loads(effective.read_text())!=cfg:raise ValueError('Effective config changed')
        if not effective.exists():effective.write_text(json.dumps(cfg,indent=2)+'\n')
        from scripts.benchmarks.audit_test_leakage import audit
        data=OUT/'data';source=Path('outputs/pipeline-v1/data')
        datasets={'evo':data/'evo.jsonl','evo_no_history':data/'evo_no_history.jsonl',
            'memory_only':source/'no_update.full.jsonl','state_only':source/'no_memory.full.jsonl',
            'static':source/'static.full.jsonl','evo_context_free':data/'evo_context_free.jsonl',
            'normgenesis':Path('outputs/baselines/normgenesis-balanced-v2/baseline.jsonl'),
            'normdial':Path('outputs/benchmarks/normdial-balanced-v1/baseline.jsonl'),
            'soda':Path('outputs/benchmarks/soda-balanced-v1/baseline.jsonl')}
        contexts=[Path('outputs/benchmarks/losona-prepared-v1/naive.jsonl'),Path('outputs/pipeline-v1/socialdial-evalset/contexts.jsonl')]
        leakage=audit(contexts,list(datasets.values()));report=OUT/'benchmark-leakage.json'
        report.write_text(json.dumps(leakage,indent=2)+'\n')
        if any(x['exact_matches'] for x in leakage['benchmarks']):raise ValueError('Exact benchmark overlap found; inspect the report')
        selected={'evo':datasets['evo']} if pilot else datasets
        limit=['--limit','1'] if pilot else []
        run_command(['-m','scripts.cloud.learner','predict','--base',BASE,'--config',effective,'--name','base','--output',OUT/'predictions',*limit],deadline)
        for name,dataset in selected.items():
            model=OUT/'models'/name
            run_command(['-m','scripts.cloud.learner','train','--base',BASE,'--config',effective,'--data',dataset,'--output',model],deadline)
            run_command(['-m','scripts.cloud.learner','predict','--base',BASE,'--config',effective,'--adapter',model,
                         '--name',name,'--output',OUT/'predictions',*limit],deadline)
        if pilot:
            (OUT/'complete.json').write_text(json.dumps({'gpu':gpu,'model':cfg['model_id'],'revision':cfg['model_revision'],
                'status':'engineering_pilot_complete','warning':'One item per task; not a benchmark or research result.'},indent=2)+'\n')
            print('기술 파일럿 완료. 모델 품질 결과가 아닙니다.',flush=True)
            return
        a=json.loads((OUT/'models/evo/data_budget.json').read_text())
        b=json.loads((OUT/'models/evo_no_history/data_budget.json').read_text())
        if a['selection_audit']['selected_ids_sha256']!=b['selection_audit']['selected_ids_sha256']:
            raise ValueError('History ablations used different targets')
        from scripts.benchmarks.judge_losona import read_index
        from scripts.benchmarks.score_socialdial import score
        gold=read_index('outputs/pipeline-v1/socialdial-evalset/gold.jsonl')
        pred={name:read_index(OUT/'predictions'/f'{name}-socialdial.jsonl') for name in ['base',*datasets]}
        scores={name:score(gold,items,pred['base'] if name!='base' else None) for name,items in pred.items()}
        pairs=[('evo','memory_only'),('evo','state_only'),('evo','static'),('evo','evo_no_history'),
               ('evo_context_free','normgenesis'),('evo_context_free','normdial'),('evo_context_free','soda')]
        comparisons={f'{a}-vs-{b}':score(gold,pred[a],pred[b]) for a,b in pairs}
        (OUT/'socialdial-summary.json').write_text(json.dumps({'scores':scores,'comparisons':comparisons,
            'warning':'Exploratory Chinese classification only; no human validation or population claims.'},indent=2)+'\n')
        (OUT/'complete.json').write_text(json.dumps({'gpu':gpu,'model':cfg['model_id'],'revision':cfg['model_revision'],
            'status':'gpu_predictions_complete','normad':'not transferred; local-only terms','human_evaluation':'not performed',
            'socialdial_gold_sha256':sha('outputs/pipeline-v1/socialdial-evalset/gold.jsonl'),
            'source_bundle_sha256':sha('bundle-manifest.json')},indent=2)+'\n')
        print('GPU 계산 완료. 인스턴스 과금은 자동 종료되지 않습니다.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hourly-usd',type=float,required=True);p.add_argument('--runtime-hours',type=float,required=True)
    p.add_argument('--pilot',action='store_true');p.add_argument('--model',default='qwen35-4b');a=p.parse_args();main(a.hourly_usd,a.runtime_hours,a.pilot,a.model)
