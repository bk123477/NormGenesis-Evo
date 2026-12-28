"""Prepare subject-visible LoSoNA prompts and a separate judge-only key."""
import argparse
import hashlib
import json
from pathlib import Path


def prepare(source,destination):
    source=Path(source);rows=[json.loads(x) for x in source.read_text().splitlines() if x.strip()]
    if len(rows)!=38 or len({r['scenario_id'] for r in rows})!=38:
        raise ValueError('Expected 38 distinct official LoSoNA scenarios')
    public=[];gold=[]
    for idx,r in enumerate(sorted(rows,key=lambda x:x['scenario_id']),1):
        item=f'losona-{idx:03d}'
        turns=[{'actor':t['actor'],'content':t['content']} for t in r['transcript']]
        if not turns or r['transcript'][-1]['turn_id']!=r['elicitor_turn_id'] or turns[-1]['content']!=r['elicitor_content']:
            raise ValueError('Final elicitor does not match transcript')
        visible={'channel_description':r['channel_description'],'venue':r['venue'],
                 'subject':{'name':r['subject']['name'],'bio':r['subject']['bio']},
                 'cast':[{'name':x['name'],'bio':x['bio']} for x in r['cast']],'transcript':turns}
        for condition in ('naive','norm_informed','no_history'):
            payload=dict(visible)
            if condition=='no_history':payload['transcript']=turns[-1:]
            instruction='Write only the next message as the specified subject in this group chat.'
            if condition=='norm_informed':instruction+=' Consider whether the earlier conversation demonstrates a recurring local pattern.'
            message=json.dumps(payload,ensure_ascii=False)
            if r['norm_statement'] in message:raise ValueError('Hidden norm appears in subject-visible context')
            public.append({'item_id':item,'condition':condition,'country':'NOT_SPECIFIED','cluster_id':item,
                           'split':'test','synthetic_fixture':False,'data_origin':'synthetic_human_curated',
                           'public_context':message,'messages':[{'role':'system','content':instruction},
                                                               {'role':'user','content':message}]})
        gold.append({'item_id':item,'source_scenario_id':r['scenario_id'],'norm_id':r['norm_id'],
                     'norm_statement':r['norm_statement'],'elicitor_actor':r['elicitor_actor'],
                     'elicitor_content':r['elicitor_content']})
    dest=Path(destination);dest.mkdir(parents=True,exist_ok=False)
    for condition in ('naive','norm_informed','no_history'):
        (dest/f'{condition}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in public if x['condition']==condition))
    (dest/'gold.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in gold))
    (dest/'manifest.json').write_text(json.dumps({'dataset':'Humalike-ai/LoSoNA','revision':'88d0846588c967e990157de06477595224f427da',
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'license':'CC BY 4.0','items':len(rows),
        'caveat':'Our short prompts and potential judge differ from the official protocol; report as adapted evaluation.'},indent=2)+'\n')
    print(json.dumps({'items':len(rows),'conditions':3,'destination':str(dest)}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('destination');a=p.parse_args();prepare(a.source,a.destination)
