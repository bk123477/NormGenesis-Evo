"""Screen exact and character-shingle overlaps; similar meaning can be missed."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import re


def normalize(text):
    return ''.join(ch for ch in text.casefold() if ch.isalnum())


def shingles(text,n=6):
    text=normalize(text)
    return {text[i:i+n] for i in range(max(0,len(text)-n+1))}


def audit(candidates, original_root):
    rows=[json.loads(x) for x in Path(candidates).read_text().splitlines() if x.strip()]
    source=[]
    for p in sorted((Path(original_root)/'dataset').glob('*/*.json')):
        for i,r in enumerate(json.loads(p.read_text())):
            if isinstance(r.get('scenario'),str) and r['scenario'].strip():
                source.append((f'{p.parent.name}/{p.name}:{i}',r['scenario']))
    if not rows or not source:raise ValueError('Both scenario sets must be nonempty')
    postings=defaultdict(list); corpus=[]
    for idx,(_,text) in enumerate(source):
        grams=shingles(text);corpus.append(grams)
        for g in grams:postings[g].append(idx)
    results=[]
    for row in rows:
        grams=shingles(row['context']);hits=Counter()
        for g in grams:hits.update(postings.get(g,()))
        matches=[]
        for idx,overlap in hits.most_common(30):
            union=len(grams)+len(corpus[idx])-overlap
            matches.append({'source_id':source[idx][0],'jaccard':overlap/union if union else 0})
        matches.sort(key=lambda x:x['jaccard'],reverse=True)
        results.append({'item_id':row['id'],'matches':matches[:3]})
    exact=Counter(normalize(x['context']) for x in rows)
    return {'items':len(rows),'source_scenarios':len(source),'exact_internal_duplicate_excess':sum(n-1 for n in exact.values()),
            'high_overlap_count_0_5':sum(bool(r['matches']) and r['matches'][0]['jaccard']>=.5 for r in results),
            'matches':results,'caveat':'6-character lexical shingles only; translations, paraphrases and semantic leakage can be missed. A numerical threshold is a triage rule, not a validity guarantee.'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('candidates');p.add_argument('original_root');p.add_argument('output');a=p.parse_args()
    result=audit(a.candidates,a.original_root)
    with Path(a.output).open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='matches'}))
