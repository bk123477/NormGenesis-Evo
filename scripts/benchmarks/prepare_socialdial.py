"""Prepare a dialogue-disjoint Chinese SocialDial adherence/violation diagnostic."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import random


def decode_concatenated(text):
    decoder=json.JSONDecoder();i=0;rows=[]
    while i<len(text):
        while i<len(text) and text[i].isspace():i+=1
        if i==len(text):break
        row,i=decoder.raw_decode(text,i);rows.append(row)
    return rows


def prepare(source,destination,n=60,seed=42):
    source=Path(source);rows=decode_concatenated(source.read_text());groups=defaultdict(list)
    if len({r['ID'] for r in rows})!=len(rows):raise ValueError('Duplicate SocialDial dialogue IDs')
    for r in rows:
        turns=r['Dialogue'];rule=r['Norm Rule']
        for i,t in enumerate(turns):
            label=t['Violation Tag']
            if label not in {'violation','adherence'} or i==0:continue
            prior=[x['Utterance'] for x in turns[:i]]
            if not all(isinstance(x,str) and x.strip() for x in prior+[t['Utterance']]):continue
            groups[label].append({'source_id':r['ID'],'prior':prior,'utterance':t['Utterance'],
                                  'rule':{'action':rule['action'],'context':rule['context']},'label':label})
    if n<1 or any(len(groups[k])<n for k in ('violation','adherence')):raise ValueError('Insufficient labeled examples')
    rng=random.Random(seed);used=set();chosen=[]
    for label in ('adherence','violation'):
        candidates=groups[label][:];rng.shuffle(candidates);count=0
        for c in candidates:
            if c['source_id'] in used:continue
            used.add(c['source_id']);chosen.append(c);count+=1
            if count==n:break
        if count<n:raise ValueError('Insufficient dialogue-disjoint examples')
    rng.shuffle(chosen);public=[];gold=[]
    for i,r in enumerate(chosen,1):
        item=f'socialdial-{i:04d}'
        context={'norm_action':r['rule']['action'],'norm_context':r['rule']['context'],
                 'prior_utterances':r['prior'],'target_utterance':r['utterance']}
        public.append({'item_id':item,'country':'CN','cluster_id':item,'split':'test','synthetic_fixture':False,
                       'data_origin':'released_human_written_dialogue','messages':[{'role':'system','content':
                       '根据给定社会规范判断目标话语。只输出 adherence 或 violation，不要解释。'},
                       {'role':'user','content':json.dumps(context,ensure_ascii=False)}]})
        gold.append({'item_id':item,'source_dialogue_id':r['source_id'],'label':r['label']})
    dest=Path(destination);dest.mkdir(parents=True,exist_ok=False)
    (dest/'contexts.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in public))
    (dest/'gold.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in gold))
    report={'repository':'https://github.com/zhanhl316/SocialDial','revision':'0fde471be7b7cf12b33fcb7647931dc0e9b28743',
            'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'source_dialogues':len(rows),'seed':seed,
            'items':len(chosen),'labels':dict(Counter(x['label'] for x in chosen)),
            'limits':'Chinese only; one annotated turn per dialogue; None labels excluded rather than treated as non-violation. Source license/rights and cross-corpus overlap require review.'}
    (dest/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('destination');p.add_argument('--per-class',type=int,default=60);p.add_argument('--seed',type=int,default=42);a=p.parse_args();prepare(a.source,a.destination,a.per_class,a.seed)
