"""Paired scenario-bootstrap delta for adapted LoSoNA judgments."""
import argparse
import json
from pathlib import Path
import statistics
from scripts.benchmarks.judge_losona import cluster_interval,read_index


def compare(left,right,seed=42,repetitions=2000):
    if left.keys()!=right.keys() or len(left)!=38:raise ValueError('Both systems must have the same 38 scenarios')
    diffs=[];clusters=[]
    for item in sorted(left):
        a,b=left[item]['compliant'],right[item]['compliant']
        if type(a) is not bool or type(b) is not bool:raise ValueError('Boolean judgments required')
        if left[item].get('norm_id') != right[item].get('norm_id'):raise ValueError('Norm clusters must match')
        diffs.append(int(a)-int(b))
        clusters.append(left[item].get('norm_id'))
    ci,norms=cluster_interval(diffs,clusters,seed,repetitions)
    return {'delta_accuracy_at_1':statistics.mean(diffs),'paired_norm_cluster_bootstrap_ci95':ci,
            'scenarios':len(diffs),'norm_clusters':norms,'seed':seed,'warning':'Adapted automatic judge, one response, synthetic English scenarios; not official LoSoNA accuracy-at-3 or human validation.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('left');p.add_argument('right');p.add_argument('output');a=p.parse_args()
    r=compare(read_index(a.left),read_index(a.right))
    with Path(a.output).open('x') as f:json.dump(r,f,indent=2)
    print(json.dumps(r))
