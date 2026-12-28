"""Score adapted NormAd with country-stratified norm-cluster bootstrap."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import random
import re
import statistics
from scripts.benchmarks.judge_losona import read_index


def classify(text):
    if not isinstance(text,str):raise ValueError('Prediction must be text')
    m=re.fullmatch(r'\s*(yes|no|neutral)[.!]?\s*',text,re.I)
    return m.group(1).lower() if m else 'invalid'


def score(gold,pred,baseline=None,seed=42,repetitions=2000):
    if gold.keys()!=pred.keys() or not gold or (baseline is not None and gold.keys()!=baseline.keys()):
        raise ValueError('Gold and prediction IDs must match exactly')
    groups={};clusters=defaultdict(lambda:defaultdict(list));paired=defaultdict(lambda:defaultdict(list))
    for key,g in gold.items():
        result=classify(pred[key]['response']);correct=float(result==g['label'])
        cluster=g.get('cluster_id',key);country=g['country']
        c=groups.setdefault(country,Counter());c['n']+=1;c['correct']+=correct;c['invalid']+=result=='invalid'
        c[f"gold_{g['label']}"]+=1;c[f"pred_{result}"]+=1
        clusters[country][cluster].append(correct)
        if baseline is not None:paired[country][cluster].append(correct-float(classify(baseline[key]['response'])==g['label']))
    rng=random.Random(seed)
    def estimate(g):return statistics.mean(statistics.mean(v for rows in country.values() for v in rows) for country in g.values())
    def interval(g):
        draws=[]
        for _ in range(repetitions):
            means=[]
            for country in g.values():
                sampled=rng.choices(list(country.values()),k=len(country))
                means.append(statistics.mean(v for rows in sampled for v in rows))
            draws.append(statistics.mean(means))
        draws.sort();return [draws[int(.025*repetitions)],draws[int(.975*repetitions)]]
    result={'countries':{k:{**v,'accuracy':v['correct']/v['n']} for k,v in groups.items()},
            'macro_country_accuracy':estimate(clusters),'ci95':interval(clusters),
            'norm_clusters_by_country':{k:len(v) for k,v in clusters.items()},'bootstrap_seed':seed,
            'warning':'Adapted strict format, English classification, uncalibrated gold; invalid outputs count as incorrect. Clusters use exact rule text, not a semantic family audit. Not dialogue quality.'}
    if baseline is not None:result['paired_accuracy_delta']={'estimate':estimate(paired),'ci95':interval(paired)}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('gold');p.add_argument('predictions');p.add_argument('output');p.add_argument('--compare');a=p.parse_args()
    r=score(read_index(a.gold),read_index(a.predictions),read_index(a.compare) if a.compare else None);path=Path(a.output)
    with path.open('x') as f:json.dump(r,f,indent=2)
    print(json.dumps(r))
