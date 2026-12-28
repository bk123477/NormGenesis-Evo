"""Exploratory paired world-level estimates of model-reported probe changes."""
import argparse
import json
import random
import sqlite3
import statistics
from pathlib import Path


def load_world(folder,scope,metric):
    root=Path(folder);info=json.loads((root/'summary.json').read_text())
    db=sqlite3.connect(f'file:{(root/"world.sqlite").resolve()}?mode=ro',uri=True)
    try: rows=db.execute('SELECT phase,actor,payload FROM probes WHERE scope=?',(scope,)).fetchall()
    finally:db.close()
    groups={}
    for phase,actor,payload in rows:
        value=json.loads(payload)[metric]
        groups.setdefault(actor,{})[phase]=value
    if not groups or any(set(p)!={'pre','post'} for p in groups.values()):raise ValueError('Incomplete paired pre/post probes')
    change=statistics.mean(p['post']-p['pre'] for p in groups.values())
    return info,change


def analyze(left,right,scope='same',metric='acceptance',seed=42,repetitions=2000):
    if metric not in {'acceptance','expected_others'}:raise ValueError('Unsupported metric')
    def grouped(paths):
        rows={}
        for path in paths:
            info,value=load_world(path,scope,metric);s=info['world_seed']
            if s in rows:raise ValueError('Duplicate world seed')
            rows[s]=(info,value)
        return rows
    a,b=grouped(left),grouped(right)
    if set(a)!=set(b) or len(a)<2:raise ValueError('At least two matching independent world seeds required')
    if len({v[0]['condition'] for v in a.values()})!=1 or len({v[0]['condition'] for v in b.values()})!=1:raise ValueError('Each side must contain one condition')
    if any(a[s][0]['pair_fingerprint']!=b[s][0]['pair_fingerprint'] for s in a):raise ValueError('Paired worlds differ beyond condition')
    diffs=[a[s][1]-b[s][1] for s in sorted(a)];rng=random.Random(seed)
    samples=sorted(statistics.mean(rng.choices(diffs,k=len(diffs))) for _ in range(repetitions))
    return {'scope':scope,'metric':metric,'left_condition':next(iter(a.values()))[0]['condition'],
            'right_condition':next(iter(b.values()))[0]['condition'],'worlds':len(diffs),
            'paired_differences':dict(zip(map(str,sorted(a)),diffs)), 'mean_difference':statistics.mean(diffs),
            'ci95':[samples[int(.025*repetitions)],samples[int(.975*repetitions)]],
            'warning':'Exploratory self-reported probe changes; not behavioral compliance, human data, or proof of diffusion. Few worlds yield unstable intervals.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--left',nargs='+',required=True);p.add_argument('--right',nargs='+',required=True)
    p.add_argument('--scope',default='same');p.add_argument('--metric',choices=['acceptance','expected_others'],default='acceptance');p.add_argument('--output',required=True);a=p.parse_args()
    report=analyze(a.left,a.right,a.scope,a.metric)
    with Path(a.output).open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report))
