"""Pair AI-labeled behavior changes at independent-world level."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics
from scripts.cloud import backup
from scripts.cloud.run import sha


def load(path,scope,judge):
    path=Path(path);backup.verify(path);meta=json.loads((path/'summary.json').read_text())
    world=Path(meta['world']);backup.verify(world)
    if meta['world_manifest_sha256']!=sha(world/'backup-manifest.json'):raise ValueError('Source world changed')
    details=json.loads((world/'summary.json').read_text())
    if judge not in meta['judges'] or scope not in details['probes']:raise ValueError('Unknown judge or probe scope')
    pairs=defaultdict(dict)
    for line in (path/'judgments.jsonl').read_text().splitlines():
        row=json.loads(line)
        if row['judge']!=judge or row['scope']!=scope:continue
        if row['phase'] not in ('pre','post') or row['phase'] in pairs[row['actor']]:raise ValueError('Duplicate or invalid phase')
        pairs[row['actor']][row['phase']]=row['stance']
    if set(pairs)!=set(range(len(details['initial_acceptance']))):raise ValueError('Incomplete agent coverage')
    included=[];excluded=0
    for actor,votes in pairs.items():
        if set(votes)!={'pre','post'}:raise ValueError('Missing paired phase')
        if any(x not in ('supports_yes','opposes_yes') for x in votes.values()):excluded+=1;continue
        included.append(int(votes['post']=='supports_yes')-int(votes['pre']=='supports_yes'))
    return meta,statistics.mean(included) if included else None,{'included_agents':len(included),'excluded_conditional_or_unclear':excluded}


def analyze(left,right,judge,scope='same',seed=42,repetitions=2000):
    def index(paths):
        result={}
        for path in paths:
            meta,value,count=load(path,scope,judge);key=(meta['country'],meta['world_seed'])
            if key in result:raise ValueError('Duplicate world')
            result[key]=(meta,value,count)
        return result
    a,b=index(left),index(right)
    if not a or a.keys()!=b.keys():raise ValueError('Paired worlds must match')
    diffs=defaultdict(list);excluded=[];coverage=[]
    for key in sorted(a):
        x,dx,cx=a[key];y,dy,cy=b[key]
        if x['pair_fingerprint']!=y['pair_fingerprint'] or x['condition']==y['condition']:raise ValueError('Worlds are not paired conditions')
        coverage.append({'country':key[0],'seed':key[1],'left':cx,'right':cy})
        if dx is None or dy is None:excluded.append(list(key));continue
        diffs[key[0]].append(dx-dy)
    report={'judge':judge,'scope':scope,'paired_worlds':sum(map(len,diffs.values())),'coverage':coverage,'excluded_worlds':excluded,
            'difference':None,'ci95':None,'seed':seed,
            'warning':'Uncalibrated AI labels of AI-generated probe utterances, conditional on clear stances; not causal diffusion, human norms, or population evidence.'}
    if diffs:
        def mean(d):return statistics.mean(statistics.mean(v) for v in d.values())
        rng=random.Random(seed);samples=sorted(mean({k:rng.choices(v,k=len(v)) for k,v in diffs.items()}) for _ in range(repetitions))
        report['difference']=mean(diffs);report['ci95']=[samples[int(.025*repetitions)],samples[int(.975*repetitions)]]
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--left',nargs='+',required=True);p.add_argument('--right',nargs='+',required=True);p.add_argument('--judge',required=True)
    p.add_argument('--scope',default='same');p.add_argument('--output',required=True);a=p.parse_args()
    result=analyze(a.left,a.right,a.judge,a.scope)
    with Path(a.output).open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result))
