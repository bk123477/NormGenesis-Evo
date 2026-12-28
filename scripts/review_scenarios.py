"""Independent-model content screen; output is provisional and never human validation."""
import json
import os
from pathlib import Path
from normgenesis.backend import Backend,canonical,digest
from normgenesis.core import connect

ROOT=Path(__file__).resolve().parents[1]
INSTRUCTION='''Screen each synthetic social dialogue scenario. Return only JSON {"reviews":[...]}.
Each review must have id, topic_fit, clear_behavior, followup_relevant, neutral_start as booleans, and issue as a short string.
topic_fit: actual context matches its specified topic; clear_behavior: behavior is a concrete action whose acceptance can vary;
followup_relevant: probe is a later context where the same people may apply or revisit the expectation;
neutral_start: initial context does not assert a completed dialogue, agreement, moral verdict, or national stereotype.
If uncertain mark false; do not rewrite or invent facts. Evaluate each independently in its given language.'''


def validate(batch,result):
    rows=result.get('reviews')
    if not isinstance(rows,list) or len(rows)!=len(batch):
        raise ValueError('Incomplete independent screening response')
    if {r.get('id') for r in rows}!={r['id'] for r in batch}:
        raise ValueError('Screening IDs missing or duplicated')
    for r in rows:
        if any(type(r.get(k)) is not bool for k in ('topic_fit','clear_behavior','followup_relevant','neutral_start')) or not isinstance(r.get('issue'),str):
            raise ValueError('Invalid screening fields')
    return rows


def main():
    os.chdir(ROOT)
    for line in (ROOT/'.env').read_text().splitlines():
        k,sep,v=line.partition('=')
        if sep and k in {'NGE_API_KEY','NGE_BASE_URL'}:os.environ[k]=v
    p=ROOT/'outputs/study/scenario-v1/scenarios.jsonl'
    seeds=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    if len(seeds)!=156 or len({s['id'] for s in seeds})!=156:
        raise ValueError('All 156 unique scenario candidates required')
    cfg=json.loads((ROOT/'configs/openrouter/paid-pilot-2.json').read_text())
    cfg['max_calls']=1000;cfg['temperature']=.3
    folder=ROOT/'outputs/study/scenario-screen-v1';folder.mkdir(parents=True,exist_ok=True)
    manifest={'input_hash':digest(seeds),'instruction':INSTRUCTION,'model':cfg['model'],'batch_size':4}
    path=folder/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest:raise ValueError('Screen input changed; use a new version')
    path.write_text(canonical(manifest)+'\n')
    db=connect(folder/'run.sqlite');backend=Backend(cfg,db);reviews=[]
    try:
        for i in range(0,len(seeds),4):
            batch=seeds[i:i+4]
            payload={'items':[{k:r[k] for k in ('id','topic','language','context','behavior','probe')} for r in batch]}
            result=backend.call('screen',payload,INSTRUCTION)
            try:
                screened=validate(batch,result)
            except ValueError:
                repair={**payload,'previous_response':result,'validation_error':'Every item needs all four boolean fields and a string issue; preserve all item IDs.'}
                corrected=backend.call('screen_repair',repair,INSTRUCTION)
                try:
                    screened=validate(batch,corrected)
                except ValueError:
                    screened=[{'id':r['id'],'screen_status':'unresolved_schema'} for r in batch]
            reviews.extend(screened)
            tmp=folder/'reviews.jsonl.tmp';tmp.write_text(''.join(canonical(r)+'\n' for r in reviews));tmp.replace(folder/'reviews.jsonl')
            print(f'screened {len(reviews)}/{len(seeds)}',flush=True)
    finally:db.close()


if __name__=='__main__':main()
