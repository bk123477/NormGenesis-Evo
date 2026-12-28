"""Blind and AI-judge completed world-training transfer predictions."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import uuid
from scripts.cloud import backup,full_study,run
from scripts.review_upgrade import ai_factorial,ai_judge,ai_score,world_data_suite,world_eval_suite,world_train_suite
from scripts.transfer.study import make_packet

ROOT=Path(__file__).resolve().parents[2]
CASES=Path('outputs/review-upgrade/ai-pilot-v3/contexts.jsonl')
CONFIGS=[Path('configs/openrouter/paid-pilot-1.json'),Path('configs/openrouter/paid-pilot-2.json')]


def comparisons(seed):
    items=[('evo-vs-memory','full-history','memory-history'),('history-training','full-history','full-no-history'),
           ('history-input','full-history','full-no-input-history'),('retrieved-input','full-history','full-retrieved-history'),
           ('oracle-input','full-history','full-oracle-history')]
    if seed==41:items.extend([('evo-vs-base','full-history','base-history'),('base-retrieval','base-history','base-retrieved-history'),
                              ('base-no-history','base-history','base-no-input-history'),('base-oracle','base-history','base-oracle-history')])
    return items


def run_one(contexts,left,right,dest):
    provenance={'contexts':run.sha(contexts),'left':run.sha(left),'right':run.sha(right),
                'judge_configs':{str(p):run.sha(p) for p in CONFIGS},
                'judge_code_sha256':run.sha(ai_judge.__file__),'score_code_sha256':run.sha(ai_score.__file__),
                'factorial_code_sha256':run.sha(ai_factorial.__file__),
                'warning':'AI-authored cases and AI judgments, not human data or representative norms.'}
    dest.mkdir(parents=True,exist_ok=True);frozen=dest/'input-manifest.json'
    finished=(dest/'backup-manifest.json').exists()
    if finished:backup.verify(dest)
    if frozen.exists() and json.loads(frozen.read_text())!=provenance:raise ValueError('Judge input changed; choose a new directory')
    if finished:
        if not frozen.is_file():raise ValueError('Completed judge backup lacks input provenance')
        print(f'검증된 완료 평가 재사용: {dest}',flush=True);return
    if not frozen.exists():
        if any(dest.iterdir()):raise ValueError('Existing output without input manifest')
        frozen.write_text(json.dumps(provenance,indent=2)+'\n')
    packet=dest/'packet'
    if packet.exists() and not (packet/'private/manifest.json').is_file():
        packet.rename(dest/('packet.incomplete.'+uuid.uuid4().hex))
    if not packet.exists():make_packet(contexts,left,right,packet,42)
    else:
        manifest=json.loads((packet/'private/manifest.json').read_text())
        expected=[provenance['contexts'],provenance['left'],provenance['right']]
        if [x['sha256'] for x in manifest['sources'][:3]]!=expected:raise ValueError('Existing blind packet source changed')
    judge=dest/'judge';ai_judge.run(packet,CONFIGS,judge)
    scored=dest/'scores';score_marker=dest/'score-inputs.json'
    score_inputs={'judgments':run.sha(judge/'judgments.jsonl'),'key':run.sha(packet/'private/key.jsonl')}
    if scored.exists() and not score_marker.exists():
        scored.rename(dest/('scores.incomplete.'+uuid.uuid4().hex))
    if scored.exists():
        if not score_marker.is_file() or json.loads(score_marker.read_text())!=score_inputs:raise ValueError('Unverified existing AI score; preserve and inspect')
    else:
        ai_score.score(packet,judge/'judgments.jsonl',scored);score_marker.write_text(json.dumps(score_inputs,indent=2)+'\n')
    for i in (1,2):
        report=ai_factorial.analyze(contexts,scored/f'judge-{i}.csv')
        path=dest/f'factorial-judge-{i}.json'
        if path.exists():
            if json.loads(path.read_text())!=report:raise ValueError('Factorial result changed; preserve and inspect')
        else:path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    backup.create(dest);backup.verify(dest)


def main():
    os.chdir(ROOT)
    env=Path('.env');allowed={'NGE_API_KEY','NGE_BASE_URL','NGE_JUDGE_API_KEY','NGE_JUDGE_BASE_URL'}
    if env.exists():
        for line in env.read_text().splitlines():
            key,sep,value=line.partition('=')
            if sep and key in allowed:os.environ[key]=value
    with Path('outputs/cloud-results/.suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        world_data_suite.prepare(world_train_suite.DATA);world_train_suite.prepare();world_eval_suite.prepare()
        jobs=[]
        for model in world_eval_suite.MODELS:
            prior=full_study.existing_backup(model,False,Path('outputs/cloud-transfer/nge-bundle-v1/bundle-manifest.json'))
            if prior is None:raise ValueError('Verified original model backup required')
            base_hash=json.loads((prior/'models/evo/training-manifest.json').read_text())['base_manifest_sha256']
            cohorts={c:Path('outputs/world-training-results')/f'{model}-{c}' for c in ('full','memory_only')}
            for condition,path in cohorts.items():
                if not world_train_suite.completed(path,model,condition,base_hash):raise ValueError('Training backup missing')
            for seed in world_eval_suite.SEEDS:
                evaluation=Path('outputs/world-eval-results')/f'{model}-{seed}'
                if not world_eval_suite.completed(evaluation,model,seed,base_hash,cohorts):raise ValueError('Evaluation backup missing')
                for name,left,right in comparisons(seed):jobs.append((model,seed,name,evaluation/left/'predictions.jsonl',evaluation/right/'predictions.jsonl'))
        for i,(model,seed,name,left,right) in enumerate(jobs,1):
            print(f'[AI judge {i}/{len(jobs)}] {model} seed={seed} {name}',flush=True)
            run_one(CASES,left,right,Path('outputs/world-ai-judgments')/f'{model}-{seed}-{name}')
    print('AI 판정 및 로컬 결과 검증 완료. 인간 평가는 별도입니다.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.parse_args();main()
