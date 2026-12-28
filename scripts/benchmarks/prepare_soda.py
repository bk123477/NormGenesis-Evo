"""Reservoir-sample SODA dialogues and produce a dyadic context-free training baseline."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from scripts.prepare_baseline import clean,transform

REV='fdc848ab0183208ea7808206c91c724414d0a071'
SYSTEM='Continue naturally as the specified speaker. Preserve legitimate disagreement; do not invent demographic stereotypes.'


def examples(row):
    dialogue=row.get('dialogue');speakers=row.get('speakers')
    if not isinstance(dialogue,list) or not isinstance(speakers,list) or len(dialogue)!=len(speakers) or len(dialogue)<2:
        return []
    if any(not isinstance(x,str) or not x.strip() for x in dialogue+speakers) or len(set(speakers))!=2:return []
    conversation=[{'speaker':s,'utterance':t} for s,t in zip(speakers,dialogue)]
    result=[]
    for i,t in enumerate(conversation[1:],1):
        public={'context':'','relationship':'','history':[],'speaker':t['speaker'],'conversation':conversation[:i]}
        row_id=f"soda:{row['original_index']}:t{i}"
        item={'id':row_id,'source_id':f"soda:{row['original_index']}",'source_revision':REV,'country':'EN_NOT_SPECIFIED',
              'split':'train','family':None,'condition':'released_soda','synthetic_fixture':False,
              'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(public,ensure_ascii=False)},
                          {'role':'assistant','content':t['utterance']}]}
        clean=transform(item)
        if clean:clean['review_scope']='automated_structure_only_no_human_validation';result.append(clean)
    return result


def eligible_row(row):
    dialogue=row.get('dialogue');speakers=row.get('speakers')
    if not isinstance(dialogue,list) or not isinstance(speakers,list) or len(dialogue)!=len(speakers) or len(dialogue)<2:
        return False
    if any(not isinstance(x,str) or not x.strip() for x in dialogue+speakers) or len(set(speakers))!=2:
        return False
    return len({speaker for speaker,text in zip(speakers,dialogue) if clean(text)})==2


def prepare(source,dest,n=300,seed=42):
    import pyarrow.parquet as pq
    if n<1:raise ValueError('Positive sample required')
    f=pq.ParquetFile(source);rng=random.Random(seed);sample=[];eligible=0;seen=Counter()
    for batch in f.iter_batches(batch_size=4096,columns=['dialogue','speakers','original_index','split']):
        for row in batch.to_pylist():
            if row['split']!='train':raise ValueError('Only official SODA training split may be sampled')
            if not eligible_row(row):continue
            eligible+=1
            if len(sample)<n:sample.append(row)
            else:
                index=rng.randrange(eligible)
                if index<n:sample[index]=row
    if len(sample)<n:raise ValueError('Insufficient eligible dialogues')
    sample=[examples(row) for row in sample]
    if any(not group for group in sample):raise ValueError('Sample contains unusable dialogues')
    for ex in sample:
        for row in ex:seen[row['id']]+=1
    if max(seen.values())>1:raise ValueError('Duplicate sampled turn IDs')
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=False)
    (dest/'baseline.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for group in sample for x in group))
    h=hashlib.sha256()
    with Path(source).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    report={'source':'https://huggingface.co/datasets/allenai/soda','revision':REV,'source_sha256':h.hexdigest(),
            'seed':seed,'eligible_dialogues':eligible,'sampled_dialogues':n,'examples':sum(map(len,sample)),
            'license':'CC BY 4.0','limits':'English only, dyadic subset, automated structural review; no human dialogue or cultural representation claims.'}
    (dest/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('output');p.add_argument('--dialogues',type=int,default=300);p.add_argument('--seed',type=int,default=42);a=p.parse_args();prepare(a.source,a.output,a.dialogues,a.seed)
