"""Exploratory AI-judged 2x2 preference interaction by AI-authored family."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import random
import statistics
from scripts.human_packet import read_index

CELLS={(h,s) for h in ('negotiated','control') for s in ('same','shift')}


def analyze(contexts,score_path,seed=42,repetitions=2000):
    context=read_index(contexts);groups=defaultdict(dict);scores={}
    for item,r in context.items():
        cell=(r.get('history_type'),r.get('scope_type'))
        if cell not in CELLS:raise ValueError('Invalid AI evaluation cell')
        group=(r['country'],r['cluster_id'])
        if cell in groups[group]:raise ValueError('Duplicate factorial cell')
        groups[group][cell]=item
    if any(set(cells)!=CELLS for cells in groups.values()):raise ValueError('Incomplete AI-authored factorial family')
    with Path(score_path).open(newline='') as f:
        for row in csv.DictReader(f):
            item=row['item_id'];r=context.get(item)
            if r is None or item in scores or (row['country'],row['cluster_id'])!=(r['country'],r['cluster_id']):raise ValueError('Score does not match evaluation cases')
            score=float(row['score'])
            if score not in (0,.5,1):raise ValueError('Invalid score')
            scores[item]=score
    worlds=defaultdict(list);excluded=[]
    for (country,family),cells in groups.items():
        if any(item not in scores for item in cells.values()):excluded.append([country,family]);continue
        worlds[country].append(scores[cells['negotiated','same']]-scores[cells['control','same']]
                               -scores[cells['negotiated','shift']]+scores[cells['control','shift']])
    report={'families_by_country':{k:len(v) for k,v in worlds.items()},'excluded_incomplete_families':excluded,
            'countries_without_complete_families':sorted({c for c,_ in groups}-set(worlds)),
            'interaction':None,'ci95':None,'seed':seed,
            'warning':'AI-authored translations and AI judgments; unadjusted exploratory interaction of relative preferences, not a correctness, causal, population or human evaluation.'}
    if worlds:
        def mean(d):return statistics.mean(statistics.mean(x) for x in d.values())
        rng=random.Random(seed);values=sorted(mean({k:rng.choices(v,k=len(v)) for k,v in worlds.items()}) for _ in range(repetitions))
        report['interaction']=mean(worlds);report['ci95']=[values[int(.025*repetitions)],values[int(.975*repetitions)]]
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--contexts',required=True);p.add_argument('--scores',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    report=analyze(a.contexts,a.scores)
    with Path(a.output).open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report))
