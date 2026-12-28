"""User-run, checkpointed study, baselines, training and adapted LoSoNA evaluation."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1]
BASE='outputs/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775'
STUDY='outputs/study/main-v2'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def command(*args):
    print('실행:',*map(str,args),flush=True)
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)


def require_file(path):
    if not Path(path).is_file():raise FileNotFoundError(f'필수 파일 없음: {path}; docs/실험_실행_가이드.md 참조')


def ledger_usage(ledger):
    import sqlite3
    with sqlite3.connect(f'file:{Path(ledger).resolve()}?mode=ro',uri=True) as db:
        used,overruns=db.execute('SELECT coalesce(sum(charged_micro),0), count(*) FILTER (WHERE charged_micro > reserved_micro) FROM spend').fetchone()
    if overruns:raise RuntimeError(f'예약액을 초과한 API 청구 {overruns}건 발견; 원장을 보존하고 확인하세요')
    return used/1e6


def training_runtime(base):
    try:
        import accelerate
        import torch
        import transformers
        from transformers import AutoTokenizer, Trainer, TrainingArguments
    except ImportError as exc:
        raise RuntimeError('로컬 학습 패키지가 없습니다. .venv/bin/pip install -e ".[train]" 후 재확인하세요.') from exc
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True)
    if not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError('로컬 토크나이저에 chat template 또는 EOS가 없습니다')
    device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    return {'device':device,'torch':torch.__version__,'transformers':transformers.__version__,'accelerate':accelerate.__version__}


def preflight(base):
    os.chdir(ROOT)
    required=['.env','configs/study/scenarios-reviewed.jsonl','configs/openrouter/paid-budget.json',
              'outputs/study/scenario-split-lexical-audit-v1.json',
              'outputs/benchmarks/losona-prepared-v1/naive.jsonl','outputs/benchmarks/losona-prepared-v1/norm_informed.jsonl',
              'outputs/benchmarks/losona-prepared-v1/no_history.jsonl','outputs/benchmarks/losona-prepared-v1/gold.jsonl',
              'outputs/benchmarks/normad-prepared-v2/country_only.jsonl','outputs/benchmarks/normad-prepared-v2/rule_given.jsonl',
              'outputs/benchmarks/normad-prepared-v2/gold.jsonl','outputs/benchmarks/normad-prepared-v2/tos.txt',
              'outputs/benchmarks/socialdial-prepared-v2/contexts.jsonl','outputs/benchmarks/socialdial-prepared-v2/gold.jsonl',
              'outputs/baselines/normgenesis-balanced-v2/baseline.jsonl','outputs/benchmarks/normdial-balanced-v1/baseline.jsonl',
              'outputs/benchmarks/soda-balanced-v1/baseline.jsonl',f'{base}/config.json',
              f'{base}/tokenizer.json',f'{base}/tokenizer_config.json']
    for path in required:require_file(path)
    audit=json.loads(Path('outputs/study/scenario-split-lexical-audit-v1.json').read_text())
    if audit['source_sha256']!=sha('configs/study/scenarios-reviewed.jsonl'):
        raise ValueError('시나리오 지문이 중복 검사와 다릅니다. 새 감사를 수행하고 변경 영향을 검토하세요.')
    if not list(Path(base).glob('*.safetensors')):raise FileNotFoundError('로컬 learner weights가 없습니다')
    runtime=training_runtime(base)
    keys=set()
    for line in Path('.env').read_text().splitlines():
        key,sep,value=line.partition('=')
        if sep and value:keys.add(key)
    if not {'NGE_API_KEY','NGE_BASE_URL','NGE_JUDGE_API_KEY','NGE_JUDGE_BASE_URL'} <= keys:raise ValueError('.env에 API 설정 4개가 필요합니다')
    policy=json.loads(Path('configs/openrouter/paid-budget.json').read_text())
    if policy['cap_usd']!=10 or set(policy['models'])!={'qwen/qwen3.8-flash','nvidia/nemotron-3.5-lightning'}:
        raise ValueError('승인된 USD10 정책 또는 모델이 변경됐습니다')
    ledger=Path('outputs/openrouter/paid-spend.sqlite')
    if not ledger.exists():raise FileNotFoundError('공통 비용 원장이 없습니다; 빈 원장을 임의 생성하지 마세요')
    used=ledger_usage(ledger)
    print(json.dumps({'ready':True,'paid_cap_usd':10,'charged_or_reserved_usd':used,'baseline_models':4,
                      'scenario_pairs_over_lexical_threshold':audit['pairs_at_or_above_threshold'],
                      'training_runtime':runtime,
                      'warning':'원화 결제액은 환율·수수료에 따라 다름. 인간 평가는 별도.'},ensure_ascii=False))


def ensure_generated(path,marker,sources,creator):
    path=Path(path);marker=Path(marker);fingerprint={str(x):sha(x) for x in sources}
    if marker.exists():
        if not path.exists() or json.loads(marker.read_text())!=fingerprint:raise ValueError(f'기존 산출물과 입력이 다릅니다: {path}')
        return
    if path.exists():
        preserved=path.with_name(path.name+'.incomplete.'+uuid.uuid4().hex)
        path.rename(preserved)
        print(f'미완료 산출물 보존: {preserved}',flush=True)
    creator();marker.write_text(json.dumps(fingerprint,indent=2)+'\n')


def run_all(out,base,budget,max_length,skip_probes=False,workers=4):
    os.chdir(ROOT);preflight(base);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    command('-m','scripts.run_study','--output',STUDY,'--workers',workers)
    source=Path(STUDY)/'study-manifest.json';generation_report=out/'generation-report.json'
    ensure_generated(generation_report,Path(str(generation_report)+'.pipeline-manifest.json'),[source],
        lambda:command('-m','scripts.report_costs',STUDY,generation_report))
    if not skip_probes:command('-m','scripts.run_probes',STUDY,out/'probes','--workers',workers)
    data=out/'data'
    ensure_generated(data,data/'pipeline-manifest.json',[source],lambda:command('-m','scripts.collect_training',STUDY,data))
    paired=out/'paired';full=data/'evo.full.jsonl';without=data/'evo.no_history.jsonl'
    ensure_generated(paired,paired/'pipeline-manifest.json',[full,without],lambda:command('-m','scripts.match_training_views',full,without,base,paired,'--budget',budget,'--max-length',max_length))
    contextfree=out/'evo-context-free.jsonl'
    ensure_generated(contextfree,Path(str(contextfree)+'.pipeline-manifest.json'),[full],lambda:command('-m','scripts.prepare_context_free',full,contextfree))
    datasets={'evo':paired/'full.jsonl','evo_no_history':paired/'no_history.jsonl',
              'memory_only':data/'no_update.full.jsonl','state_only':data/'no_memory.full.jsonl','static':data/'static.full.jsonl',
              'evo_context_free':contextfree,'normgenesis':Path('outputs/baselines/normgenesis-balanced-v2/baseline.jsonl'),
              'normdial':Path('outputs/benchmarks/normdial-balanced-v1/baseline.jsonl'),
              'soda':Path('outputs/benchmarks/soda-balanced-v1/baseline.jsonl')}
    # Freeze one common SocialDial test set after exact matching against every training source.
    social_source=Path('outputs/benchmarks/socialdial-prepared-v2/contexts.jsonl')
    social_gold_source=Path('outputs/benchmarks/socialdial-prepared-v2/gold.jsonl')
    social_set=out/'socialdial-evalset';training_sources=list(datasets.values())
    ensure_generated(social_set,social_set/'pipeline-manifest.json',[social_source,social_gold_source,*training_sources],
        lambda:command('-m','scripts.benchmarks.filter_socialdial_overlap',social_source,social_gold_source,social_set,*training_sources))
    benchmark_contexts=[Path('outputs/benchmarks/losona-prepared-v1/naive.jsonl'),
                        Path('outputs/benchmarks/normad-prepared-v2/country_only.jsonl'),social_set/'contexts.jsonl']
    leakage=out/'benchmark-leakage.json'
    ensure_generated(leakage,Path(str(leakage)+'.pipeline-manifest.json'),[*benchmark_contexts,*training_sources],
        lambda:command('-m','scripts.benchmarks.audit_test_leakage','--contexts',*benchmark_contexts,'--training',*training_sources,'--output',leakage))
    findings=json.loads(leakage.read_text())
    if any(x['exact_matches'] for x in findings['benchmarks']):raise ValueError('Benchmark overlap remains; inspect benchmark-leakage.json')
    models={'base':Path(base)}
    for name,dataset in datasets.items():
        model=out/'models'/name;report=model/'data_budget.json'
        if report.exists():
            meta=json.loads(report.read_text())
            if meta.get('dataset_sha256')!=sha(dataset) or meta.get('base_model')!=base or meta.get('requested_budget')!=budget or meta.get('max_length')!=max_length:
                raise ValueError(f'기존 모델의 데이터/설정이 다릅니다: {model}')
            training_meta=model/'training-manifest.json'
            if not training_meta.exists():raise ValueError(f'기존 모델의 학습 출처가 없습니다: {model}')
            details=json.loads(training_meta.read_text())
            if details.get('training_code_sha256')!=sha(Path(__file__).parent/'train_sft.py') or any(
                not (Path(base)/name).is_file() or sha(Path(base)/name)!=value for name,value in details.get('base_sha256',{}).items()):
                raise ValueError(f'기존 모델의 학습 코드 또는 기초 모델이 다릅니다: {model}')
        elif model.exists() and not (model/'training-manifest.json').exists():
            raise FileExistsError(f'출처 없는 미완료 모델을 보존하고 별도 출력 경로를 사용하세요: {model}')
        else:command('scripts/train_sft.py',dataset,base,model,'--token-budget',budget,'--max-length',max_length,'--epochs',1,'--seed',42)
        models[name]=model
    full_audit=json.loads((models['evo']/'data_budget.json').read_text()).get('selection_audit',{})
    history_audit=json.loads((models['evo_no_history']/'data_budget.json').read_text()).get('selection_audit',{})
    if not full_audit.get('selected_ids_sha256') or full_audit.get('selected_ids_sha256')!=history_audit.get('selected_ids_sha256'):
        raise ValueError('전체 이력과 이력 제거 학습의 선택 예시가 다릅니다. 모델 및 보고서를 보존하고 원인을 확인하세요.')
    predictions=out/'predictions';predictions.mkdir(exist_ok=True)
    gold=Path('outputs/benchmarks/losona-prepared-v1/gold.jsonl')
    for name,model in models.items():
        for condition in ('naive','norm_informed','no_history'):
            context=Path(f'outputs/benchmarks/losona-prepared-v1/{condition}.jsonl')
            pred=predictions/f'{name}-{condition}.jsonl'
            command('scripts/predict.py',model,context,pred,'--max-new-tokens',128)
            command('-m','scripts.benchmarks.judge_losona',context,gold,pred,out/'judgments'/f'{name}-{condition}','--workers',workers)
    normad_gold=Path('outputs/benchmarks/normad-prepared-v2/gold.jsonl')
    normad_dir=out/'normad';normad_dir.mkdir(exist_ok=True)
    for name,model in models.items():
        for condition in ('country_only','rule_given'):
            context=Path(f'outputs/benchmarks/normad-prepared-v2/{condition}.jsonl')
            pred=normad_dir/f'{name}-{condition}.jsonl'
            command('scripts/predict.py',model,context,pred,'--max-new-tokens',16)
            base_pred=normad_dir/f'base-{condition}.jsonl'
            score=normad_dir/f'{name}-{condition}.score.json'
            sources=[normad_gold,pred]+([base_pred] if name!='base' else [])
            arguments=['-m','scripts.benchmarks.score_normad',normad_gold,pred,score]
            if name!='base':arguments+=['--compare',base_pred]
            ensure_generated(score,Path(str(score)+'.pipeline-manifest.json'),sources,lambda:command(*arguments))
    social_dir=out/'socialdial';social_dir.mkdir(exist_ok=True)
    social_context=social_set/'contexts.jsonl'
    social_gold=social_set/'gold.jsonl'
    for name,model in models.items():
        pred=social_dir/f'{name}.jsonl';command('scripts/predict.py',model,social_context,pred,'--max-new-tokens',16)
        base_pred=social_dir/'base.jsonl';score=social_dir/f'{name}.score.json'
        sources=[social_gold,pred]+([base_pred] if name!='base' else [])
        arguments=['-m','scripts.benchmarks.score_socialdial',social_gold,pred,score]
        if name!='base':arguments+=['--compare',base_pred]
        ensure_generated(score,Path(str(score)+'.pipeline-manifest.json'),sources,lambda:command(*arguments))
    comparisons=out/'comparisons';comparisons.mkdir(exist_ok=True)
    pairs=[('evo','memory_only'),('evo','state_only'),('evo','static'),('evo','evo_no_history'),
           ('evo_context_free','normgenesis'),('evo_context_free','normdial'),('evo_context_free','soda')]
    for left,right in pairs:
        for condition in ('naive','norm_informed','no_history'):
            a=out/'judgments'/f'{left}-{condition}'/'judgments.jsonl'
            b=out/'judgments'/f'{right}-{condition}'/'judgments.jsonl'
            result=comparisons/f'{left}-vs-{right}-{condition}.json'
            ensure_generated(result,Path(str(result)+'.pipeline-manifest.json'),[a,b],
                lambda:command('-m','scripts.benchmarks.compare_losona',a,b,result))
    for benchmark in ('normad','socialdial'):
        folder=comparisons/benchmark;folder.mkdir(exist_ok=True)
        for left,right in pairs:
            conditions=('country_only','rule_given') if benchmark=='normad' else ('',)
            for condition in conditions:
                suffix=f'-{condition}' if condition else ''
                directory=normad_dir if benchmark=='normad' else social_dir
                benchmark_gold=normad_gold if benchmark=='normad' else social_gold
                a=directory/f'{left}{suffix}.jsonl';b=directory/f'{right}{suffix}.jsonl'
                result=folder/f'{left}-vs-{right}{suffix}.json'
                ensure_generated(result,Path(str(result)+'.pipeline-manifest.json'),[benchmark_gold,a,b],
                    lambda:command('-m',f'scripts.benchmarks.score_{benchmark}',benchmark_gold,a,result,'--compare',b))
    packets=out/'human-packets';packets.mkdir(exist_ok=True)
    context=Path('outputs/benchmarks/losona-prepared-v1/naive.jsonl')
    for comparator in ('memory_only','evo_no_history'):
        left=predictions/'evo-naive.jsonl';right=predictions/f'{comparator}-naive.jsonl'
        destination=packets/f'losona-evo-vs-{comparator}'
        ensure_generated(destination,destination/'pipeline-manifest.json',[context,gold,left,right],
            lambda:command('-m','scripts.human_packet',context,left,right,destination,'--clusters',gold))
    summary={'generation_report':json.loads(generation_report.read_text()),
             'losona_scores':{p.parent.name:json.loads(p.read_text()) for p in sorted((out/'judgments').glob('*/score.json'))},
             'losona_comparisons':{p.name:json.loads(p.read_text()) for p in sorted(comparisons.glob('*.json')) if not p.name.endswith('.pipeline-manifest.json')},
             'normad_scores':{p.name:json.loads(p.read_text()) for p in sorted(normad_dir.glob('*.score.json'))},
             'socialdial_scores':{p.name:json.loads(p.read_text()) for p in sorted(social_dir.glob('*.score.json'))},
             'normad_comparisons':{p.name:json.loads(p.read_text()) for p in sorted((comparisons/'normad').glob('*.json')) if not p.name.endswith('.pipeline-manifest.json')},
             'socialdial_comparisons':{p.name:json.loads(p.read_text()) for p in sorted((comparisons/'socialdial').glob('*.json')) if not p.name.endswith('.pipeline-manifest.json')},
             'warning':'Adapted automatic benchmarks only; no human validity or official benchmark reproduction.'}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print('자동 계산 단계 완료. 인간 평가와 최종 논문 검토는 별도입니다.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','run'])
    p.add_argument('--output',default='outputs/pipeline-v1');p.add_argument('--base',default=BASE)
    p.add_argument('--token-budget',type=int,default=20000);p.add_argument('--max-length',type=int,default=512)
    p.add_argument('--skip-probes',action='store_true',help='후속 probe 생략: 전체 프로토콜 미완료')
    p.add_argument('--workers',type=int,default=4,help='독립 API 작업 동시 실행 수 (1–8, 기본 4)')
    a=p.parse_args()
    if a.token_budget<1 or a.max_length<2:p.error('token-budget과 max-length는 양수여야 합니다')
    if not 1<=a.workers<=8:p.error('workers must be between 1 and 8')
    if a.action=='preflight':preflight(a.base)
    else:
        lock=Path(str(a.output)+'.lock');lock.parent.mkdir(parents=True,exist_ok=True)
        with lock.open('a') as handle:
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError('이미 같은 파이프라인이 실행 중입니다') from None
            run_all(a.output,a.base,a.token_budget,a.max_length,a.skip_probes,a.workers)
