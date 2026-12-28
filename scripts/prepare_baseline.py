"""Prepare a stratified, structurally checked original-corpus baseline for exploratory training."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import random
import re


def clean(text):
    return re.sub(r'\s+', ' ', re.sub(r'\([^()]*\)|（[^（）]*）',' ',text)).strip()


def transform(row):
    public=json.loads(row['messages'][1]['content'])
    conversation=[]
    for t in public['conversation']:
        if t['speaker']=='stage_direction':continue
        text=clean(t['utterance'])
        if text:conversation.append({'speaker':t['speaker'],'utterance':text})
    target=clean(row['messages'][-1]['content'])
    if not conversation or not target:return None
    speaker=public['speaker'];mapping={}
    for name in [t['speaker'] for t in conversation]+[speaker]:
        if name not in mapping:mapping[name]=f'speaker_{len(mapping)+1}'
    if len(mapping)!=2:return None
    for turn in conversation:turn['speaker']=mapping[turn['speaker']]
    public={'context':'','relationship':'','history':[],'speaker':mapping[speaker],'conversation':conversation}
    result=dict(row,review_status='approved',review_scope='automated_structural_only_no_human_validation')
    result['messages']=[row['messages'][0],{'role':'user','content':json.dumps(public,ensure_ascii=False)},
                        {'role':'assistant','content':target}]
    return result


def prepare(source,overlap,destination,n=50,seed=42):
    overlap_data=json.loads(Path(overlap).read_text())
    if overlap_data.get('high_overlap_count_0_5')!=0 or overlap_data.get('exact_internal_duplicate_excess')!=0:
        raise ValueError('Lexical overlap flags require investigation before baseline preparation')
    grouped=defaultdict(lambda:defaultdict(list));excluded=Counter()
    with Path(source).open() as f:
        for line in f:
            row=json.loads(line);kind=row['source_id'].split('.json:')[0].rsplit('_',1)[-1]
            group=(row['country'],kind)
            if group[0] not in {'US','CN','KR'} or group[1] not in {'adherence','violation','v2r'}:
                raise ValueError('Unknown source subgroup')
            transformed=transform(row)
            if transformed is None:excluded[group]+=1
            else:grouped[group][row['source_id']].append(transformed)
    if n<1 or len(grouped)!=9 or any(len(v)<n for v in grouped.values()):
        raise ValueError('Insufficient eligible dialogues for balanced sampling')
    rng=random.Random(seed);chosen=[];counts={}
    for group,dialogs in sorted(grouped.items()):
        ids=rng.sample(sorted(dialogs),n)
        for key in ids:chosen.extend(dialogs[key])
        counts[':'.join(group)]={'dialogues':n,'turns':sum(len(dialogs[k]) for k in ids),
                                 'excluded_turns_before_sampling':excluded[group]}
    dest=Path(destination);dest.mkdir(parents=True,exist_ok=False)
    (dest/'baseline.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in chosen))
    report={'seed':seed,'dialogues_per_country_type':n,'examples':len(chosen),'counts':counts,
            'source_sha256':hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            'overlap_report_sha256':hashlib.sha256(Path(overlap).read_bytes()).hexdigest(),
            'status':'exploratory_structural_approval_not_human_validity',
            'limits':'Character overlap is not semantic overlap; source parser and stage-direction removal introduce selection bias. Context-free comparison only; no evaluation results.'}
    (dest/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('overlap');p.add_argument('destination')
    p.add_argument('--dialogues-per-group',type=int,default=50);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    print(json.dumps(prepare(a.source,a.overlap,a.destination,a.dialogues_per_group,a.seed),indent=2))
