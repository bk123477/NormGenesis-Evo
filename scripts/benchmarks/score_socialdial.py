"""Score the adapted SocialDial binary diagnostic with dialogue-level bootstrap."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import statistics
from scripts.benchmarks.judge_losona import read_index


def classify(text):
    if not isinstance(text,str):raise ValueError('Prediction must be text')
    m=re.fullmatch(r'\s*(adherence|violation)[.!]?\s*',text,re.I)
    return m.group(1).lower() if m else 'invalid'


def score(gold,pred,baseline=None,seed=42,repetitions=2000):
    if not gold or gold.keys()!=pred.keys() or (baseline is not None and gold.keys()!=baseline.keys()):raise ValueError('Item IDs must match')
    if len({g['source_dialogue_id'] for g in gold.values()})!=len(gold):raise ValueError('Each item must use a distinct source dialogue')
    correct=[];delta=[];matrix=Counter()
    for key,g in sorted(gold.items()):
        guess=classify(pred[key]['response']);ok=float(guess==g['label']);correct.append(ok);matrix[f"{g['label']}->{guess}"]+=1
        if baseline is not None:delta.append(ok-float(classify(baseline[key]['response'])==g['label']))
    rng=random.Random(seed)
    def interval(a):
        vals=sorted(statistics.mean(rng.choices(a,k=len(a))) for _ in range(repetitions))
        return [vals[int(.025*repetitions)],vals[int(.975*repetitions)]]
    result={'accuracy':statistics.mean(correct),'ci95':interval(correct),'items':len(correct),'confusion':dict(matrix),'seed':seed,
            'warning':'Adapted strict-output Chinese classification; invalid output is incorrect. Source overlaps with other corpora require audit; not human dialogue quality.'}
    if baseline is not None:result['paired_accuracy_delta']={'estimate':statistics.mean(delta),'ci95':interval(delta)}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('gold');p.add_argument('predictions');p.add_argument('output');p.add_argument('--compare');a=p.parse_args()
    r=score(read_index(a.gold),read_index(a.predictions),read_index(a.compare) if a.compare else None)
    with Path(a.output).open('x') as f:json.dump(r,f,indent=2)
    print(json.dumps(r))
