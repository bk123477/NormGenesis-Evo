"""Balance structurally screened bilingual NormDial training dialogues."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import random
from scripts.prepare_baseline import transform


def prepare(source,dest,n=50,seed=42):
    source=Path(source);groups=defaultdict(lambda:defaultdict(list));removed=Counter()
    for line in source.read_text().splitlines():
        row=json.loads(line);parts=row['source_id'].split('/')
        group=(row['country'],parts[2])
        if group[0] not in {'US','CN'} or group[1] not in {'adherence','violation'}:raise ValueError('Unknown source stratum')
        text=transform(row)
        if text is None:removed[group]+=1
        else:
            text['condition']='released_normdial'
            text['review_scope']='automatic_label_stripping_and_structure_only_no_human_validation'
            groups[group][row['source_id']].append(text)
    if n<1 or len(groups)!=4 or any(len(g)<n for g in groups.values()):raise ValueError('Insufficient eligible dialogues')
    rng=random.Random(seed);selected=[];counts={}
    for key,dialogs in sorted(groups.items()):
        ids=rng.sample(sorted(dialogs),n)
        for item in ids:selected.extend(dialogs[item])
        counts[':'.join(key)]={'dialogues':n,'turns':sum(len(dialogs[x]) for x in ids),'excluded_turns':removed[key]}
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=False)
    (dest/'baseline.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
    report={'seed':seed,'examples':len(selected),'counts':counts,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'status':'exploratory_automatic_structural_review_not_human_validation',
            'limits':'English/Chinese only; source license not specified; parser selection and semantic overlap are unresolved. No pre-existing independent split.'}
    (dest/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('output');p.add_argument('--dialogues-per-group',type=int,default=50);p.add_argument('--seed',type=int,default=42);a=p.parse_args();prepare(a.source,a.output,a.dialogues_per_group,a.seed)
