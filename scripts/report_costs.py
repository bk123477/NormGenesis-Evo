"""Summarize observed API use and wall time by condition, including rejected outputs."""
import json
from collections import Counter,defaultdict
from pathlib import Path
import sqlite3


def report(folder):
    folder=Path(folder)
    manifest=json.loads((folder/'study-manifest.json').read_text())
    attempts=defaultdict(list)
    path=folder/'attempts.jsonl'
    if path.exists():
        for line in path.read_text().splitlines():
            row=json.loads(line);job=row.get('last_job',row.get('job'))
            if job:attempts[job['output']].append(row)
    groups=defaultdict(lambda:dict(planned_runs=0,completed_runs=0,events=0,turns=0,requests_with_usage=0,
                                  input_tokens=0,output_tokens=0,reported_cost_usd=0,pass_wall_seconds=0,
                                  judge_outcomes=Counter(),successful_probe_calls=0,validation_retry_json_calls=0,float_normalizations=0))
    for job in manifest['jobs']:
        group=groups[job['condition']];group['planned_runs']+=1
        for a in attempts[job['output']]:group['pass_wall_seconds']+=a.get('pass_wall_seconds',0)
        dbpath=Path(job['output'])/'run.sqlite'
        if not dbpath.exists():continue
        db=sqlite3.connect(dbpath)
        try:
            events=[json.loads(x[0]) for x in db.execute('select payload from events')]
            raw=[json.loads(x[0]) for x in db.execute('select response from raw_responses')]
            group['successful_probe_calls']+=db.execute("select count(*) from calls where kind='probe'").fetchone()[0]
            group['validation_retry_json_calls']+=db.execute("select count(*) from calls where substr(kind,-length('_validation_retry'))='_validation_retry'").fetchone()[0]
            if db.execute("select 1 from sqlite_master where type='table' and name='recovery_audit'").fetchone():
                group['float_normalizations']+=db.execute('select count(*) from recovery_audit').fetchone()[0]
        finally:db.close()
        group['events']+=len(events);group['turns']+=sum(len(e['turns']) for e in events)
        group['judge_outcomes'].update(e['judge']['outcome'] for e in events)
        group['completed_runs']+=len(events)==2
        for item in raw:
            u=item.get('usage') or {}
            if isinstance(u.get('cost'),(int,float)):
                group['requests_with_usage']+=1;group['input_tokens']+=u.get('prompt_tokens',0)
                group['output_tokens']+=u.get('completion_tokens',0);group['reported_cost_usd']+=u['cost']
    return {'conditions':dict(groups),'caveat':'Costs may include probes already run; successful_probe_calls excludes rejected or failed probes. validation_retry_json_calls counts parsed JSON retries, including those failing semantic validation; it excludes malformed or HTTP-failed requests. float_normalizations counts explicit, audited no-evidence rounding corrections (<=1e-12). Malformed responses with usage are counted; unknown costs are only in the global ledger. Wall time includes cached replays and overlap. Judge outcome labels are uncalibrated diagnostics, not validated V2R or human quality.'}


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('folder');p.add_argument('output');a=p.parse_args()
    r=report(a.folder)
    with Path(a.output).open('x') as f:json.dump(r,f,indent=2)
    print(json.dumps(r,indent=2))
