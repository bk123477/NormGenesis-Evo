"""Export public world dialogues into aligned history/no-history train views."""
import argparse
import hashlib
import json
import sqlite3
from pathlib import Path
from scripts.cloud.backup import verify

SYSTEM='Continue the dialogue naturally using the visible conversation and context. Do not assume agreement is required.'


def extract(path):
    root=Path(path);verify(root);summary=json.loads((root/'summary.json').read_text())
    if summary.get('split')!='train':raise ValueError('Only explicitly train-split worlds may be exported; pilot/test are forbidden')
    if not summary.get('family_id') or summary['family_id']=='unspecified' or not summary.get('model_manifest_sha256'):
        raise ValueError('World family and generator model provenance required')
    if summary['condition'] not in ('full','memory_only'):raise ValueError('Unsupported source condition')
    db=sqlite3.connect(f'file:{(root/"world.sqlite").resolve()}?mode=ro',uri=True)
    try:events=[json.loads(p) for _,p in db.execute('SELECT step,payload FROM events ORDER BY step')]
    finally:db.close()
    if len(events)!=summary['interactions']:raise ValueError('Incomplete world interactions')
    histories={i:[] for i in range(len(summary['initial_acceptance']))};full=[];without=[]
    for event in events:
        turns=event['turns'];participants=event['participants']
        if len(turns)!=2 or [t['speaker'] for t in turns]!=participants:raise ValueError('Invalid public turns')
        for position,turn in enumerate(turns):
            actor=turn['speaker'];prefix=turns[:position]
            if not isinstance(turn['utterance'],str) or not turn['utterance'].strip():raise ValueError('Empty target')
            identity=f"{summary['country']}:{summary['family_id']}:{summary['model_manifest_sha256']}:{summary['world_seed']}:{event['step']}:{actor}"
            def make(history):
                content={'topic':summary['topic'],'prior_public_encounters':history,'current_dialogue':prefix}
                return {'id':identity,'country':summary['country'],'family_id':summary['family_id'],'split':'train','synthetic_fixture':False,
                        'origin':'AI-simulated world','condition':summary['condition'],
                        'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(content,ensure_ascii=False)},
                                    {'role':'assistant','content':turn['utterance']}]}
            full.append(make(list(histories[actor])));without.append(make([]))
        for actor in participants:histories[actor].append({'participants':participants,'turns':turns})
    return summary,full,without


def export(paths,out,audit_path):
    audit=json.loads(Path(audit_path).read_text())
    if not audit.get('pass_exact') or audit.get('exact_cross_split_topics'):
        raise ValueError('A passing split audit is required')
    audited={(row['path'],row['manifest_sha256']) for row in audit['sources'] if row['split']=='train'}
    full=[];nohistory=[];sources=[];ids=set()
    for path in paths:
        actual=(str(Path(path).resolve()),hashlib.sha256((Path(path)/'backup-manifest.json').read_bytes()).hexdigest())
        if actual not in audited:raise ValueError('Training world is absent from the frozen split audit')
        summary,a,b=extract(path)
        for row in a:
            if row['id'] in ids:raise ValueError('Duplicate world training example')
            ids.add(row['id'])
        full.extend(a);nohistory.extend(b)
        sources.append({'path':str(Path(path).resolve()),'manifest_sha256':hashlib.sha256((Path(path)/'backup-manifest.json').read_bytes()).hexdigest(),
                        'condition':summary['condition'],'family_id':summary['family_id'],'seed':summary['world_seed']})
    if not full:raise ValueError('No training examples')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    for name,rows in [('history',full),('no_history',nohistory)]:
        with (out/f'{name}.jsonl').open('x') as f:
            for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    hashes={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ('history.jsonl','no_history.jsonl')}
    (out/'manifest.json').write_text(json.dumps({'sources':sources,'split_audit_sha256':hashlib.sha256(Path(audit_path).read_bytes()).hexdigest(),'outputs_sha256':hashes,'examples':len(full),'origin':'AI-simulated worlds',
        'warning':'No private beliefs or future turns; pilot and test worlds excluded. Family-level split must be audited externally.'},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'output':str(out),'examples':len(full)}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worlds',nargs='+',required=True);p.add_argument('--split-audit',required=True);p.add_argument('--output',required=True);a=p.parse_args();export(a.worlds,a.output,a.split_audit)
