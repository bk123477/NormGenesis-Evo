"""Create budgeted, explicitly model-authored scenario candidates from frozen topic seeds."""
import argparse
import json
import os
from pathlib import Path
from normgenesis.backend import Backend, canonical, digest
from normgenesis.core import connect

ROOT = Path(__file__).resolve().parents[1]
INSTRUCTION = '''Write one compact synthetic social-norm negotiation scenario in the requested language.
Return JSON with exactly these nonempty string fields: context, relationship, behavior, probe.
Two adult peers with legitimate differing preferences must discuss a concrete behavior, not a correct answer.
context: a neutral starting situation, no dialogue, no ending, no demographic stereotypes (max 90 words).
relationship: their relationship (max 10 words).
behavior: a clear action whose personal acceptance can range from 0=reject to 1=accept (max 15 words).
probe: a later situation with the SAME two people where the negotiated expectation could matter (max 50 words).
Do not specify their eventual agreement or assert how a national population behaves.
Use only the topic provided; avoid factual claims about law, religion, or national cultural rules.
All fields must use the requested language. This is constructed material, not a human-authored benchmark.'''


def validate_scenario(result):
    fields = {'context','relationship','behavior','probe'}
    if set(result) != fields or any(not isinstance(result[k], str) or not result[k].strip() or len(result[k]) > 1800 for k in fields):
        raise ValueError('Invalid scenario schema')
    if result['context'].strip() == result['probe'].strip():
        raise ValueError('Probe must be a distinct follow-up situation')


def build(limit=None):
    os.chdir(ROOT)
    for line in (ROOT/'.env').read_text().splitlines():
        key,sep,value=line.partition('=')
        if sep and key in {'NGE_API_KEY','NGE_BASE_URL'}:
            os.environ[key]=value
    seeds=json.loads((ROOT/'configs/study/scenario-seeds.json').read_text())
    cfg=json.loads((ROOT/'configs/openrouter/paid-pilot-1.json').read_text())
    cfg['max_calls']=1000
    cfg['temperature']=.3
    folder=ROOT/'outputs/study/scenario-v1'
    folder.mkdir(parents=True,exist_ok=True)
    db=connect(folder/'run.sqlite')
    manifest={'seeds_hash':digest(seeds),'instruction':INSTRUCTION,'model':cfg['model'],
              'temperature':cfg['temperature'],'max_tokens':cfg['max_tokens'],'status':'constructed_candidates'}
    manifest_path=folder/'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Scenario generation inputs changed; use a new version')
    manifest_path.write_text(canonical(manifest)+'\n')
    backend=Backend(cfg,db)
    rows=[]
    try:
        for seed in seeds[:limit]:
            result=backend.call('scenario',seed,INSTRUCTION)
            validate_scenario(result)
            rows.append({**seed,**result,'family':seed['id'],'scope':seed['id'],
                         'evidence_status':'constructed_vignette','review_status':'pending'})
            temporary=folder/'scenarios.jsonl.tmp'
            temporary.write_text(''.join(canonical(r)+'\n' for r in rows))
            temporary.replace(folder/'scenarios.jsonl')
            print(f"scenario {len(rows)}/{len(seeds)} {seed['id']}",flush=True)
    finally:
        db.close()
    return {'scenarios':len(rows),'expected':len(seeds),'status':'pending_content_review'}


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    print(json.dumps(build(a.limit)))
