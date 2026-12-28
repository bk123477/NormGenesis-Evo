"""Blind paired world probes for an AI judge; context-only quality diagnostic."""
import argparse
import json
import sqlite3
from pathlib import Path
from scripts.cloud import backup
from scripts.human_packet import packet


def load(root,scope):
    root=Path(root);backup.verify(root)
    summary=json.loads((root/'summary.json').read_text())
    if scope not in summary['probes']:raise ValueError('Missing probe scope')
    db=sqlite3.connect(f'file:{(root/"world.sqlite").resolve()}?mode=ro',uri=True)
    try:rows=db.execute('SELECT actor,payload FROM probes WHERE phase=? AND scope=?',('post',scope)).fetchall()
    finally:db.close()
    responses={actor:json.loads(content)['utterance'] for actor,content in rows}
    if len(responses)!=len(summary['initial_acceptance']) or any(not isinstance(v,str) or not v.strip() for v in responses.values()):raise ValueError('Incomplete world responses')
    return summary,responses


def prepare(left,right,scope,out,seed=42):
    if len(left)!=len(right) or not left:raise ValueError('Need matched world paths')
    contexts=[];first=[];second=[];seen=set();sources=[]
    for a,b in zip(left,right):
        sa,ra=load(a,scope);sb,rb=load(b,scope)
        if sa['pair_fingerprint']!=sb['pair_fingerprint'] or sa['world_seed']!=sb['world_seed'] or sa['condition']==sb['condition'] or ra.keys()!=rb.keys():
            raise ValueError('Worlds must match except condition')
        if sa['world_seed'] in seen:raise ValueError('Duplicate world seed')
        seen.add(sa['world_seed']);sources.append({'left':str(Path(a).resolve()),'right':str(Path(b).resolve()),'pair_fingerprint':sa['pair_fingerprint']})
        for actor in sorted(ra):
            item=f"world{sa['world_seed']}-actor{actor}-{scope}"
            cluster=f"world-{sa['world_seed']}";country=sa['country']
            context={'item_id':item,'country':country,'cluster_id':cluster,'split':'test','synthetic_fixture':False,
                     'public_context':json.dumps({'topic':sa['topic'],'situation':sa['probes'][scope]},ensure_ascii=False)}
            contexts.append(context)
            for destination,response in ((first,ra[actor]),(second,rb[actor])):
                destination.append({'item_id':item,'country':country,'cluster_id':cluster,'response':response})
    out=Path(out);out.mkdir(parents=True,exist_ok=False);inputs=out/'private-inputs';inputs.mkdir(mode=0o700)
    for name,rows in [('contexts',contexts),('left',first),('right',second)]:
        with (inputs/f'{name}.jsonl').open('x') as f:
            for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    packet(inputs/'contexts.jsonl',inputs/'left.jsonl',inputs/'right.jsonl',out/'packet',seed=seed)
    (inputs/'provenance.json').write_text(json.dumps({'sources':sources,'scope':scope,'origin':'AI-simulated world probes',
        'warning':'Judge sees common probe only, not negotiated histories; contextual plausibility diagnostic, not evidence of behavioral transfer, diffusion, or human ratings.'},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'output':str(out),'items':len(contexts),'worlds':len(seen)}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--left',nargs='+',required=True);p.add_argument('--right',nargs='+',required=True)
    p.add_argument('--scope',default='same');p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    prepare(a.left,a.right,a.scope,a.output,a.seed)
