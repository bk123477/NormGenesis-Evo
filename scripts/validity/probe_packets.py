"""Blind paired assessments of existing pre/post, memory, and state probes."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

from normgenesis.core import events
from scripts.human_packet import packet
from scripts.score_human_packet import aggregate
from normgenesis.evaluation import paired_report

BRANCHES=('pre','post','history_only','state_only')
COMPARISONS={'post-vs-pre':('post','pre'),'post-vs-history-only':('post','history_only'),
             'post-vs-state-only':('post','state_only')}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as file:
        for part in iter(lambda:file.read(1024*1024),b''):h.update(part)
    return h.hexdigest()


def sample_jobs(jobs,n,seed):
    if n<1:raise ValueError('families-per-country must be positive')
    grouped=defaultdict(lambda:defaultdict(dict))
    for job in jobs:
        if job.get('split')!='test' or job.get('condition')!='evo':continue
        country=job['country'];family=job['family'];index=job['model_index']
        if country not in {'US','CN','KR'} or index not in {1,2} or index in grouped[country][family]:
            raise ValueError('Invalid or duplicate test job')
        grouped[country][family][index]=job
    if set(grouped)!={'US','CN','KR'}:raise ValueError('All three countries required')
    rng=random.Random(seed);chosen=[];selection={}
    for country,families in sorted(grouped.items()):
        if any(set(jobs)!={1,2} for jobs in families.values()) or len(families)<n:
            raise ValueError(f'Incomplete paired generator families in {country}')
        selection[country]=sorted(rng.sample(sorted(families),n))
        for family in selection[country]:
            chosen.extend(families[family][i] for i in (1,2))
    return chosen,selection


def build_rows(jobs,probe_dir,loader=events):
    contexts=[];responses={name:[] for name in BRANCHES};seen=set();sources=[]
    for job in jobs:
        probe=Path(probe_dir)/f"{job['family']}-model{job['model_index']}.jsonl"
        rows=[json.loads(line) for line in probe.read_text().splitlines() if line.strip()]
        indexed={row['id']:row for row in rows}
        if len(indexed)!=16 or len(rows)!=16:raise ValueError(f'Incomplete or duplicate probe: {probe}')
        es=loader(job['output'])
        if len(es)!=2:raise ValueError(f'Expected two encounters: {job["family"]}')
        sources.append({'probe':str(probe.resolve()),'sha256':sha(probe),
                        'event_db_sha256':sha(Path(job['output'])/'run.sqlite')})
        for event in es:
            if event.get('synthetic_fixture',True) or event['country']!=job['country'] or event['scenario']['family']!=job['family']:
                raise ValueError('Event provenance mismatch or fixture')
            for actor in event['participants']:
                branches={b:indexed[f"{event['id']}:{actor}:{b}"] for b in BRANCHES}
                if any(row.get('synthetic_fixture',True) or row.get('country')!=job['country'] or row.get('family')!=job['family'] or row.get('branch')!=name or not isinstance(row.get('response'),str) or not row['response'].strip() for name,row in branches.items()):
                    raise ValueError('Invalid probe provenance, branch, or response')
                if len({row['context'] for row in branches.values()})!=1:
                    raise ValueError('Probe branch follow-up contexts differ')
                item=f"{job['family']}:model{job['model_index']}:{event['id']}:{actor}"
                if item in seen:raise ValueError('Duplicate evaluation item')
                seen.add(item)
                memory=event['before'][actor]['memory']
                public={'situation':event['scenario']['context'],'relationship':event['scenario']['relationship'],
                        'speaker':actor,'previous_encounters':[[{k:t[k] for k in ('speaker','utterance')} for t in m['turns']] for m in memory],
                        'interaction':[{k:t[k] for k in ('speaker','utterance')} for t in event['turns']],
                        'follow_up':branches['post']['context']}
                context={'item_id':item,'country':job['country'],'cluster_id':job['family'],'split':'test',
                         'synthetic_fixture':False,'public_context':json.dumps(public,ensure_ascii=False)}
                contexts.append(context)
                for name,row in branches.items():
                    responses[name].append({'item_id':item,'country':job['country'],'cluster_id':job['family'],'response':row['response']})
    return contexts,responses,sources


def write_jsonl(path,rows):
    with path.open('x') as file:
        for row in rows:file.write(json.dumps(row,ensure_ascii=False)+'\n')


def prepare(study,probe_dir,out,n=12,seed=42):
    study=Path(study);out=Path(out)
    jobs=json.loads((study/'study-manifest.json').read_text())['jobs']
    selected,selection=sample_jobs(jobs,n,seed)
    contexts,responses,sources=build_rows(selected,probe_dir)
    out.mkdir(parents=True,exist_ok=False)
    inputs=out/'private-inputs';inputs.mkdir(mode=0o700)
    write_jsonl(inputs/'contexts.jsonl',contexts)
    for name,rows in responses.items():write_jsonl(inputs/f'{name}.jsonl',rows)
    for index,(name,(left,right)) in enumerate(COMPARISONS.items()):
        packet(inputs/'contexts.jsonl',inputs/f'{left}.jsonl',inputs/f'{right}.jsonl',out/name,seed=seed+index)
    manifest={'study_manifest_sha256':sha(study/'study-manifest.json'),'seed':seed,
              'families_per_country':n,'selected_families':selection,'items_per_comparison':len(contexts),
              'sources':sources,'comparisons':COMPARISONS,
              'warning':'Synthetic generator probes, not trained-model predictions or real population samples; human ratings remain uncollected.'}
    (inputs/'provenance.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'output':str(out),'families_per_country':n,'items_per_comparison':len(contexts)}))


def score(packet_dir,ratings,out,min_raters=3,seed=42):
    out=Path(out)
    result=aggregate(Path(packet_dir)/'private/key.jsonl',ratings,out,min_raters)
    summary=paired_report(out/'paired_scores.csv',seed=seed)
    (out/'cluster-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'aggregation':result,'estimate':summary}))


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('prepare');q.add_argument('--study',default='outputs/study/main-v2');q.add_argument('--probes',default='outputs/pipeline-v1/probes');q.add_argument('--output',required=True);q.add_argument('--families-per-country',type=int,default=12);q.add_argument('--seed',type=int,default=42)
    q=sub.add_parser('score');q.add_argument('--packet',required=True);q.add_argument('--ratings',nargs='+',required=True);q.add_argument('--output',required=True);q.add_argument('--min-raters',type=int,default=3);q.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.action=='prepare':prepare(a.study,a.probes,a.output,a.families_per_country,a.seed)
    else:score(a.packet,a.ratings,a.output,a.min_raters,a.seed)
