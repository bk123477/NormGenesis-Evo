"""Materialize isolated communities and run paired main conditions under the shared cap."""
import argparse
import copy
import fcntl
import functools
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path
from normgenesis.backend import canonical, digest
from normgenesis.core import run, load_config
from normgenesis.evaluation import summarize
import normgenesis.core as core
from scripts import resilience

ROOT=Path(__file__).resolve().parents[1]
CONDITIONS=('evo','no_update','no_memory','static')


def materialize(scenarios, folder, replicate=0, update_rate=None):
    folder=Path(folder)
    scenarios=list(scenarios)
    if not scenarios or len({r['id'] for r in scenarios}) != len(scenarios):
        raise ValueError('Empty or duplicated scenario IDs')
    jobs=[]
    for index,s in enumerate(scenarios):
        if s.get('review_status') != 'engineering_reviewed':
            raise ValueError('Scenario requires recorded engineering content review')
        base=json.loads((ROOT/'configs/openrouter/paid-pilot-1.json').read_text())
        pack=json.loads((ROOT/f"configs/openrouter/countries/{s['country'].lower()}.json").read_text())
        pack['scope_note']='Model-authored constructed scenario; engineering-reviewed, not native-human validation or population grounding.'
        pack['scenarios']=[{k:s[k] for k in ('id','family','scope','split','context','probe','behavior','relationship')}]
        family_seed = int(digest(s['id'])[:8],16)
        schedule_seed = family_seed if replicate == 0 else int(digest([s['id'],replicate])[:8],16)
        for j,cell in enumerate(pack['cells']):
            # Counterbalance assigned preferences against the fixed demographic profile.
            cell['belief_samples']={s['scope']:[.2 if (family_seed+j)%2 == 0 else .8]}
            cell['source_refs']=['CONSTRUCTED_STUDY_V1',s['id']]
        family=folder/s['id']
        family.mkdir(parents=True,exist_ok=True)
        put_immutable(family/'country.json',pack)
        for actor in (1,2):
            template=json.loads((ROOT/f'configs/openrouter/paid-pilot-{actor}.json').read_text())
            for condition in CONDITIONS:
                cfg=copy.deepcopy(template)
                cfg.update(countries=[str((family/'country.json').resolve())],condition=condition,
                           split=s['split'],seed=schedule_seed,study_type='constructed_vignette_study')
                if update_rate is not None: cfg['update_rate']=update_rate
                path=family/f'model{actor}-{condition}.json'
                put_immutable(path,cfg)
                load_config(path)
                jobs.append({'family':s['family'],'split':s['split'],'country':s['country'],
                             'model_index':actor,'condition':condition,'config':str(path.resolve()),
                             'output':str((family/f'model{actor}-{condition}').resolve())})
    return jobs


def put_immutable(path,obj):
    content=canonical(obj)+'\n'
    if path.exists() and path.read_text()!=content:
        raise ValueError(f'Frozen study material changed: {path}')
    if not path.exists():
        path.write_text(content)


def usage_report(output):
    db=sqlite3.connect(Path(output)/'run.sqlite')
    try:
        rows=[json.loads(row[0]) for row in db.execute('SELECT usage FROM calls')]
        return {'successful_calls':len(rows),
                'input_tokens':sum(x.get('prompt_tokens',0) for x in rows),
                'output_tokens':sum(x.get('completion_tokens',0) for x in rows),
                'reported_api_cost_usd':sum(x.get('cost',0) for x in rows),
                'raw_response_records':db.execute('SELECT count(*) FROM raw_responses').fetchone()[0]}
    finally:db.close()


def execute(limit=None, source=None, folder=None, replicate=0, only_split=None, update_rate=None, workers=4):
    os.chdir(ROOT)
    folder=Path(folder) if folder else ROOT/'outputs/study/main-v2'
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.study.lock').open('a') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('이미 다른 본 실험 프로세스가 실행 중입니다') from None
        return execute_locked(limit,source,folder,replicate,only_split,update_rate,workers)


def execute_locked(limit, source, folder, replicate, only_split, update_rate, workers):
    for line in (ROOT/'.env').read_text().splitlines():
        k,sep,v=line.partition('=')
        if sep and k in {'NGE_API_KEY','NGE_BASE_URL','NGE_JUDGE_API_KEY','NGE_JUDGE_BASE_URL'}:
            os.environ[k]=v
    source=Path(source) if source else ROOT/'configs/study/scenarios-reviewed.jsonl'
    rows=[json.loads(x) for x in source.read_text().splitlines() if x.strip()]
    order={'train':0,'dev':1,'test':2}
    if only_split: rows=[row for row in rows if row['split']==only_split]
    rows.sort(key=lambda row:(order[row['split']],int(row['id'].rsplit('-',1)[-1]),row['country']))
    jobs=materialize(rows,folder,replicate,update_rate)
    put_immutable(folder/'study-manifest.json',{'scenario_hash':digest(rows),'jobs':jobs,
                  'interpretation':'Constructed model-authored scenarios; downstream/human validation separate.'})
    old_policy=folder/'recovery-policy-v1.json'
    if old_policy.exists() and json.loads(old_policy.read_text())['core_fingerprint']!=core.code_fingerprint():
        raise ValueError('이전 재시도 정책의 core fingerprint가 다릅니다')
    put_immutable(folder/'recovery-policy-v2.json',{'version':2,'validation_retries':3,'transient_attempts':3,
        'resilience_sha256':hashlib.sha256((ROOT/'scripts/resilience.py').read_bytes()).hexdigest(),
        'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'core_fingerprint':core.code_fingerprint(),
        'prior_policy_v1_sha256':hashlib.sha256(old_policy.read_bytes()).hexdigest() if old_policy.exists() else None,
        'note':'After an otherwise valid no-evidence update, normalize only a <=1e-12 floating-point difference; record it in recovery_audit. Prior responses and policies remain unchanged.'})
    def process(job):
        started=time.monotonic()
        try:
            run(job['config'],job['output'])
            return job, time.monotonic()-started, None
        except Exception as exc:
            return job, time.monotonic()-started, exc
    previous=core.checked_call
    core.checked_call=functools.partial(resilience.checked_call,previous)
    iterator=resilience.parallel_map(process,jobs[:limit],workers)
    try:
        completed=0
        for job,elapsed,error in iterator:
            if error:
                status={'state':'needs_inspection','job':job,'error':str(error),'pass_wall_seconds':elapsed}
            else:
                completed+=1
                status={'state':'running','completed_jobs_this_pass':completed,'total_jobs':len(jobs),'last_job':job,
                        'summary':summarize(job['output']), 'cumulative_usage':usage_report(job['output']),
                        'pass_wall_seconds':elapsed}
            (folder/'progress.json').write_text(canonical(status)+'\n')
            with (folder/'attempts.jsonl').open('a') as attempts: attempts.write(canonical(status)+'\n')
            print(json.dumps(status),flush=True)
            if error:raise error
        (folder/'progress.json').write_text(canonical({'state':'generation_complete' if completed==len(jobs) else 'bounded_pass_complete','completed_jobs_this_pass':completed,'total_jobs':len(jobs)})+'\n')
    finally:
        iterator.close()
        core.checked_call=previous


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--limit',type=int)
    p.add_argument('--source')
    p.add_argument('--output')
    p.add_argument('--replicate',type=int,default=0)
    p.add_argument('--only-split',choices=['train','dev','test'])
    p.add_argument('--update-rate',type=float)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if (a.replicate or a.only_split or a.update_rate is not None) and not a.output:
        p.error('Sensitivity runs require a separate --output')
    if not 1 <= a.workers <= 8:p.error('workers must be between 1 and 8')
    execute(a.limit,a.source,a.output,a.replicate,a.only_split,a.update_rate,a.workers)
