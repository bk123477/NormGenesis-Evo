"""Separate matched-exposure sensitivity study; never modifies the primary study."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid

from scripts.cloud import run
from scripts.cloud.learner import TokenizerView,read
from scripts.cloud.match_conditions import NAMES,match

ROOT=Path(__file__).resolve().parents[2]


def prepare_data(base,out,cfg):
    from transformers import AutoTokenizer
    source=Path('outputs/pipeline-v1/data')
    files={'evo':source/'evo.full.jsonl','evo_no_history':source/'evo.no_history.jsonl',
           'memory_only':source/'no_update.full.jsonl','state_only':source/'no_memory.full.jsonl',
           'static':source/'static.full.jsonl'}
    fingerprint={'sources':{name:run.sha(path) for name,path in files.items()},
                 'config':hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
                 'tokenizer':run.sha(base/'tokenizer.json'),
                 'matcher':run.sha('scripts/cloud/match_conditions.py')}
    dest=out/'data';marker=dest/'selection-manifest.json'
    if marker.exists():
        saved=json.loads(marker.read_text())
        if saved['fingerprint']!=fingerprint:raise ValueError('Matched selection inputs changed')
        if any(run.sha(dest/f'{name}.jsonl')!=saved['outputs'][name] for name in NAMES) or run.sha(dest/'selection.json')!=saved['report_sha256']:
            raise ValueError('Matched selection output changed')
        return
    if dest.exists():dest.rename(dest.with_name(dest.name+'.incomplete.'+uuid.uuid4().hex))
    dest.mkdir(parents=True)
    tokenizer=TokenizerView(AutoTokenizer.from_pretrained(base,local_files_only=True))
    selected,report=match({name:read(path) for name,path in files.items()},tokenizer,
                          cfg['token_budget'],cfg['max_length'],cfg['seed'])
    hashes={}
    for name,rows in selected.items():
        path=dest/f'{name}.jsonl'
        path.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
        hashes[name]=run.sha(path)
    (dest/'selection.json').write_text(json.dumps(report,indent=2)+'\n')
    marker.write_text(json.dumps({'fingerprint':fingerprint,'outputs':hashes,'report_sha256':run.sha(dest/'selection.json')},indent=2)+'\n')


def main(hourly,runtime_hours,pilot=False,model='qwen35-4b'):
    os.chdir(ROOT);cfg=json.loads(run.CFG.read_text());run.verify_bundle()
    models=json.loads(Path('configs/cloud/models.json').read_text())
    if model not in models:raise ValueError('Unknown model')
    cfg.update(models[model])
    if pilot:cfg['token_budget']=1000
    if not math.isfinite(hourly) or not math.isfinite(runtime_hours) or hourly<=0 or not 0<runtime_hours<=cfg['max_runtime_hours'] or hourly*runtime_hours*1600>40000:
        raise ValueError('Compute planning allowance exceeded')
    base=Path('outputs/cloud-model/qwen35-4b' if model=='qwen35-4b' else f'outputs/cloud-model/{model}')
    out=Path(f'outputs/cloud-matched{"-pilot" if pilot else ""}-{model}-v1')
    gpu=run.gpu_preflight();out.mkdir(parents=True,exist_ok=True)
    gold_path=Path('outputs/pipeline-v1/socialdial-evalset/gold.jsonl')
    with (out/'.run.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Matched study is already running') from None
        if not pilot and run.completed_backup(out,cfg,gold_path):
            print('완료된 민감도 실험 백업 검증됨.',flush=True);return
        deadline=time.monotonic()+runtime_hours*3600
        run.download(base,cfg,deadline);prepare_data(base,out,cfg)
        effective=out/'effective-config.json'
        if effective.exists() and json.loads(effective.read_text())!=cfg:raise ValueError('Effective config changed')
        if not effective.exists():effective.write_text(json.dumps(cfg,indent=2)+'\n')
        datasets={name:out/'data'/f'{name}.jsonl' for name in NAMES}
        from scripts.benchmarks.audit_test_leakage import audit
        contexts=[Path('outputs/benchmarks/losona-prepared-v1/naive.jsonl'),Path('outputs/pipeline-v1/socialdial-evalset/contexts.jsonl')]
        leakage=audit(contexts,list(datasets.values()))
        (out/'benchmark-leakage.json').write_text(json.dumps(leakage,indent=2)+'\n')
        if any(x['exact_matches'] for x in leakage['benchmarks']):raise ValueError('Exact benchmark overlap found')
        limit=['--limit','1'] if pilot else []
        run.run_command(['-m','scripts.cloud.learner','predict','--base',base,'--config',effective,'--name','base','--output',out/'predictions',*limit],deadline)
        for name,dataset in datasets.items():
            adapter=out/'models'/name
            run.run_command(['-m','scripts.cloud.learner','train','--base',base,'--config',effective,'--data',dataset,'--output',adapter],deadline)
            run.run_command(['-m','scripts.cloud.learner','predict','--base',base,'--config',effective,'--adapter',adapter,
                             '--name',name,'--output',out/'predictions',*limit],deadline)
        expected=json.loads((out/'data/selection.json').read_text())['selected_ids_sha256']
        if any(json.loads((out/'models'/name/'data_budget.json').read_text())['selection_audit']['selected_ids_sha256']!=expected for name in NAMES):
            raise ValueError('Training did not retain identical matched IDs')
        if pilot:
            (out/'complete.json').write_text(json.dumps({'gpu':gpu,'model':cfg['model_id'],'revision':cfg['model_revision'],
                'status':'engineering_pilot_complete','experiment':'matched','warning':'One item per task; not a research result.'},indent=2)+'\n')
            print('민감도 실험 기술 파일럿 완료.',flush=True);return
        from scripts.benchmarks.judge_losona import read_index
        from scripts.benchmarks.score_socialdial import score
        gold=read_index(gold_path)
        pred={name:read_index(out/'predictions'/f'{name}-socialdial.jsonl') for name in ('base',*NAMES)}
        scores={name:score(gold,items,pred['base'] if name!='base' else None) for name,items in pred.items()}
        pairs=[('evo',name) for name in NAMES if name!='evo']
        comparisons={f'{a}-vs-{b}':score(gold,pred[a],pred[b]) for a,b in pairs}
        (out/'socialdial-summary.json').write_text(json.dumps({'scores':scores,'comparisons':comparisons,
            'warning':'Exploratory Chinese classification; no human validation.'},indent=2)+'\n')
        (out/'complete.json').write_text(json.dumps({'gpu':gpu,'model':cfg['model_id'],'revision':cfg['model_revision'],
            'status':'gpu_predictions_complete','experiment':'matched','human_evaluation':'not performed',
            'socialdial_gold_sha256':run.sha(gold_path),'source_bundle_sha256':run.sha('bundle-manifest.json')},indent=2)+'\n')
        print('민감도 실험 GPU 계산 완료.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hourly-usd',type=float,required=True);p.add_argument('--runtime-hours',type=float,required=True)
    p.add_argument('--pilot',action='store_true');p.add_argument('--model',default='qwen35-4b');a=p.parse_args()
    main(a.hourly_usd,a.runtime_hours,a.pilot,a.model)
