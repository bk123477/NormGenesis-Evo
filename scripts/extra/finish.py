"""Local LoSoNA judging and reporting, using the existing OpenRouter ledger."""
import argparse
import json
import os
from pathlib import Path
from scripts.pipeline import ensure_generated,command
from scripts.cloud.compare_models import verified
from scripts.benchmarks.judge_losona import read_index

ROOT=Path(__file__).resolve().parents[2]
NAMES=('base','evo','evo_no_history','memory_only')
PAIRS=(('evo','memory_only'),('evo','evo_no_history'))


def validate_inputs(directory,names,gold):
    from scripts.pipeline import sha
    manifest=json.loads((directory/'backup-manifest.json').read_text())['files']
    verified(directory,'complete.json',manifest)
    verified(directory,'socialdial-summary.json',manifest)
    expected=read_index(gold)
    if len(expected)!=38:raise ValueError('Expected 38 LoSoNA gold scenarios')
    base_hashes=set()
    for condition in ('naive','norm_informed','no_history'):
        context=Path(f'outputs/benchmarks/losona-prepared-v1/{condition}.jsonl')
        contexts=read_index(context)
        if contexts.keys()!=expected.keys():raise ValueError('LoSoNA context and gold IDs differ')
        for name in names:
            relative=f'predictions/{name}-{condition}.jsonl'
            predictions=read_index(verified(directory,relative,manifest))
            meta=json.loads(verified(directory,relative+'.manifest.json',manifest).read_text())
            if meta.get('input_sha256')!=sha(context) or meta.get('limit') is not None:
                raise ValueError('Prediction contexts changed or use a pilot limit')
            if predictions.keys()!=expected.keys() or any(r.get('model')!=name or r.get('synthetic_fixture',True) or not isinstance(r.get('response'),str) or not r['response'].strip() for r in predictions.values()):
                raise ValueError('Prediction IDs, model labels, or responses are invalid')
            if not meta.get('base_manifest_sha256'):raise ValueError('Missing base model fingerprint')
            base_hashes.add(meta['base_manifest_sha256'])
    if len(base_hashes)!=1:raise ValueError('Predictions use different base models')


def human_packets(directory,gold):
    pred=directory/'predictions';packets=directory/'human-packets';packets.mkdir(exist_ok=True)
    context=Path('outputs/benchmarks/losona-prepared-v1/naive.jsonl')
    for other in ('memory_only','evo_no_history'):
        left=pred/'evo-naive.jsonl';right=pred/f'{other}-naive.jsonl';dest=packets/f'losona-evo-vs-{other}'
        ensure_generated(dest,dest/'pipeline-manifest.json',[context,gold,left,right],
                         lambda:command('-m','scripts.human_packet',context,left,right,dest,'--clusters',gold))


def finish(directory,workers,human_only=False):
    os.chdir(ROOT);directory=Path(directory).resolve()
    done=json.loads((directory/'complete.json').read_text())
    models=json.loads(Path('configs/extra/models.json').read_text()).values()
    if done.get('status')!='gpu_predictions_complete' or not any(done.get('model')==m['model_id'] and done.get('revision')==m['model_revision'] for m in models):
        raise ValueError('GPU results are incomplete or use a different model')
    if done.get('experiment')=='matched':
        names=('base','evo','evo_no_history','memory_only','state_only','static')
        pairs=tuple(('evo',x) for x in ('memory_only','state_only','static','evo_no_history'))
    else:
        names,pairs=NAMES,PAIRS
    gold=Path('outputs/benchmarks/losona-prepared-v1/gold.jsonl');pred=directory/'predictions'
    validate_inputs(directory,names,gold)
    human_packets(directory,gold)
    if human_only:
        print(f'블라인드 평가 자료 준비: {directory / "human-packets"}',flush=True)
        return
    judgments=directory/'local-judgments'
    total=len(names)*3+len(pairs)*3
    step=0
    for name in names:
        for condition in ('naive','norm_informed','no_history'):
            step+=1
            print(f'[LoSoNA {step}/{total}] {name} / {condition}: 판정 (완료 항목은 재사용)',flush=True)
            context=Path(f'outputs/benchmarks/losona-prepared-v1/{condition}.jsonl')
            command('-m','scripts.benchmarks.judge_losona',context,gold,pred/f'{name}-{condition}.jsonl',
                    judgments/f'{name}-{condition}','--workers',workers)
    comp=directory/'local-comparisons';comp.mkdir(exist_ok=True)
    for left,right in pairs:
        for condition in ('naive','norm_informed','no_history'):
            step+=1
            print(f'[LoSoNA {step}/{total}] {left} vs {right} / {condition}: 비교',flush=True)
            a=judgments/f'{left}-{condition}'/'judgments.jsonl';b=judgments/f'{right}-{condition}'/'judgments.jsonl'
            result=comp/f'{left}-vs-{right}-{condition}.json'
            ensure_generated(result,Path(str(result)+'.pipeline-manifest.json'),[a,b],
                             lambda:command('-m','scripts.benchmarks.compare_losona',a,b,result))
    summary={'gpu':done,'socialdial':json.loads((directory/'socialdial-summary.json').read_text()),
        'losona_scores':{p.parent.name:json.loads(p.read_text()) for p in sorted(judgments.glob('*/score.json'))},
        'losona_comparisons':{p.name:json.loads(p.read_text()) for p in sorted(comp.glob('*.json')) if not p.name.endswith('.pipeline-manifest.json')},
        'warning':'Adapted automatic diagnostics only. NormAd and human evaluation not completed.'}
    (directory/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print('자동 평가 완료. NormAd 및 인간 평가는 별도입니다.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--workers',type=int,default=4);p.add_argument('--human-only',action='store_true');a=p.parse_args()
    if not 1<=a.workers<=8:p.error('workers must be between 1 and 8')
    finish(a.directory,a.workers,a.human_only)
