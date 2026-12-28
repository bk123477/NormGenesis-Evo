"""Exact-text leakage screen between benchmark prompts and all training targets."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from scripts.audit_overlap import normalize


def audit(contexts,training):
    known=defaultdict(list)
    for source in map(Path,training):
        for line in source.read_text().splitlines():
            row=json.loads(line);target=normalize(row['messages'][-1]['content'])
            if target:known[target].append(row['id'])
    results=[]
    for path in map(Path,contexts):
        matches=[];total=0
        for line in path.read_text().splitlines():
            row=json.loads(line);payload=json.loads(row['messages'][1]['content']);total+=1
            if 'target_utterance' in payload:target=payload['target_utterance']
            elif 'story' in payload:target=payload['story']
            elif 'transcript' in payload:target=payload['transcript'][-1]['content']
            else:raise ValueError(f'Unknown benchmark schema: {path}')
            key=normalize(target)
            if key in known:matches.append({'item_id':row['item_id'],'training_ids':known[key]})
        results.append({'path':str(path),'items':total,'exact_matches':matches,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    return {'benchmarks':results,'training_sources':[{'path':str(p),'sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in training],
            'warning':'Exact normalized target matching only; translation, paraphrase, and shared scenario leakage remain possible.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--contexts',nargs='+',required=True);p.add_argument('--training',nargs='+',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    result=audit(a.contexts,a.training)
    with Path(a.output).open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({'exact_match_counts':{x['path']:len(x['exact_matches']) for x in result['benchmarks']}}))
    if any(x['exact_matches'] for x in result['benchmarks']):raise SystemExit('Exact benchmark overlap found; investigate before evaluation')
