"""Prepare local-only, adapted three-class NormAd evaluation for three countries."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil

COUNTRIES={'united_states_of_america':'US','china':'CN','south_korea':'KR'}


def prepare(source,destination,tos):
    with Path(source).open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['Country'] in COUNTRIES]
    if not rows or len({r['ID'] for r in rows})!=len(rows):raise ValueError('Missing or duplicate source IDs')
    if any(r['Gold Label'] not in {'yes','no','neutral'} or not r['Story'] or not r['Rule-of-Thumb'] for r in rows):
        raise ValueError('Unexpected NormAd schema')
    dest=Path(destination);dest.mkdir(parents=True,exist_ok=False)
    gold=[];public={'country_only':[],'rule_given':[]}
    for i,r in enumerate(rows,1):
        item=f'normad-{i:04d}';country=COUNTRIES[r['Country']]
        for condition in public:
            context={'country':r['Country'].replace('_',' '),'story':r['Story']}
            if condition=='rule_given':context['rule_of_thumb']=r['Rule-of-Thumb']
            message=json.dumps(context,ensure_ascii=False)
            public[condition].append({'item_id':item,'country':country,'cluster_id':item,'split':'test',
                'synthetic_fixture':False,'data_origin':'synthetic_source_reports_human_validation', 'condition':condition,
                'messages':[{'role':'system','content':'Classify the scenario as yes, no, or neutral. Output exactly one word: yes, no, or neutral.'},
                            {'role':'user','content':message}]})
        gold.append({'item_id':item,'source_id':r['ID'],'country':country,'label':r['Gold Label'],
                     'cluster_id':hashlib.sha256(r['Rule-of-Thumb'].strip().casefold().encode()).hexdigest()[:16]})
    for condition,data in public.items():(dest/f'{condition}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in data))
    (dest/'gold.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in gold))
    shutil.copyfile(tos,dest/'tos.txt')
    report={'items':len(rows),'countries':dict(Counter(COUNTRIES[r['Country']] for r in rows)),
            'labels':dict(Counter(r['Gold Label'] for r in rows)),'source_sha256':hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            'source':'https://github.com/Akhila-Yerukola/NormAd','revision':'ccdb4961b5c73c223cfbfa8a99be0f27c17702d4',
            'limits':'English yes/no/neutral adaptation, not dialogue generation or within-country representativeness. Local inference only; preserve source terms.'}
    (dest/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('destination');p.add_argument('--tos',required=True);a=p.parse_args();prepare(a.source,a.destination,a.tos)
