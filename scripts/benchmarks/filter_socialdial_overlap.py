"""Exclude exact target overlaps across every comparison training set."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from scripts.audit_overlap import normalize


def filter_items(contexts,gold,training,destination):
    rows=[json.loads(x) for x in Path(contexts).read_text().splitlines() if x.strip()]
    labels={r['item_id']:r for r in map(json.loads,Path(gold).read_text().splitlines())}
    if not rows or len({r['item_id'] for r in rows})!=len(rows) or {r['item_id'] for r in rows}!=labels.keys():raise ValueError('Benchmark context/gold mismatch')
    known=defaultdict(list);sources=[]
    for path in map(Path,training):
        h=hashlib.sha256(path.read_bytes()).hexdigest();sources.append({'path':str(path.resolve()),'sha256':h})
        for line in path.read_text().splitlines():
            r=json.loads(line);target=normalize(r['messages'][-1]['content'])
            if target:known[target].append(r['id'])
    keep=[];excluded=[]
    for row in rows:
        message=json.loads(row['messages'][1]['content']);target=normalize(message['target_utterance'])
        if target in known:excluded.append({'item_id':row['item_id'],'matching_training_ids':known[target]})
        else:keep.append(row)
    if not keep:raise ValueError('No benchmark examples remain')
    dest=Path(destination);dest.mkdir(parents=True,exist_ok=False)
    (dest/'contexts.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in keep))
    (dest/'gold.jsonl').write_text(''.join(json.dumps(labels[r['item_id']],ensure_ascii=False)+'\n' for r in keep))
    report={'input_items':len(rows),'retained_items':len(keep),'excluded_exact_overlap':excluded,'training_sources':sources,
            'limitations':'Exact normalized target matching only; paraphrase, translation and shared underlying scenarios can still leak.'}
    (dest/'overlap.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps({'retained':len(keep),'excluded':len(excluded)}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('contexts');p.add_argument('gold');p.add_argument('destination');p.add_argument('training',nargs='+');a=p.parse_args();filter_items(a.contexts,a.gold,a.training,a.destination)
