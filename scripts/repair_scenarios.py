"""Repair documented topic and outcome leakage defects before any study outcome exists."""
import json
import os
from pathlib import Path
from normgenesis.backend import Backend,canonical,digest
from normgenesis.core import connect
from scripts.build_study import INSTRUCTION,validate_scenario

ROOT=Path(__file__).resolve().parents[1]

def main():
    os.chdir(ROOT)
    for line in (ROOT/'.env').read_text().splitlines():
        k,sep,v=line.partition('=')
        if sep and k in {'NGE_API_KEY','NGE_BASE_URL'}:os.environ[k]=v
    source=ROOT/'outputs/study/scenario-v1/scenarios.jsonl'
    candidates=[json.loads(x) for x in source.read_text().splitlines() if x.strip()]
    findings=json.loads((ROOT/'configs/study/review-findings.json').read_text())
    if not set(findings)<= {r['id'] for r in candidates}:raise ValueError('Unknown finding ID')
    cfg=json.loads((ROOT/'configs/openrouter/paid-pilot-1.json').read_text());cfg.update(max_calls=1000,temperature=.3)
    folder=ROOT/'outputs/study/scenario-repair-v1';folder.mkdir(parents=True,exist_ok=True)
    manifest={'source_hash':digest(candidates),'findings_hash':digest(findings),'instruction':INSTRUCTION,'model':cfg['model']}
    p=folder/'manifest.json'
    if p.exists() and json.loads(p.read_text())!=manifest:raise ValueError('Repair inputs changed')
    p.write_text(canonical(manifest)+'\n')
    db=connect(folder/'run.sqlite');backend=Backend(cfg,db);rows=[]
    try:
        for row in candidates:
            if row['id'] not in findings:continue
            payload={'id':row['id'],'country':row['country'],'language':row['language'],'topic':row['topic'],'review_issue':findings[row['id']]}
            result=backend.call('scenario_repair',payload,INSTRUCTION+'\nAddress review_issue explicitly; preserve topic and avoid asserting future agreement.')
            validate_scenario(result)
            rows.append({'id':row['id'],'review_issue':findings[row['id']],'replacement':result})
            tmp=folder/'repairs.jsonl.tmp';tmp.write_text(''.join(canonical(x)+'\n' for x in rows));tmp.replace(folder/'repairs.jsonl')
            print(f'repaired {len(rows)}/{len(findings)} {row["id"]}',flush=True)
    finally:db.close()

if __name__=='__main__':main()
