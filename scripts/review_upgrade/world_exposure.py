"""Describe model-reported changes at fixed-network seed contacts, not causal diffusion."""
import argparse
import json
import sqlite3
import statistics
from pathlib import Path
from scripts.cloud.backup import verify


def analyze(root):
    root=Path(root);verify(root);summary=json.loads((root/'summary.json').read_text())
    seeds=set(summary['seed_agents']);initial=summary['initial_acceptance']
    if not seeds:raise ValueError('Explicit seed agents are required')
    db=sqlite3.connect(f'file:{(root/"world.sqlite").resolve()}?mode=ro',uri=True)
    try:events=[json.loads(p) for _,p in db.execute('SELECT step,payload FROM events ORDER BY step')]
    finally:db.close()
    if len(events)!=summary['interactions']:raise ValueError('Incomplete world')
    before=list(initial);contacts=[];first={}
    for event in events:
        if not event['turns']:continue
        a,b=event['participants']
        for actor,partner in ((a,b),(b,a)):
            after=event['states_after'][str(actor)]['acceptance']
            if actor not in seeds and partner in seeds:
                first.setdefault(actor,event['step'])
                contacts.append({'actor':actor,'partner':partner,'step':event['step'],'round':event['round'],
                                 'acceptance_before':before[actor],'acceptance_after':after,'change':after-before[actor]})
            before[actor]=after
    changes=[x['change'] for x in contacts]
    return {'condition':summary['condition'],'seed':summary['world_seed'],'seed_agents':sorted(seeds),
            'nonseed_agents':len(initial)-len(seeds),'nonseed_agents_with_direct_contact':len(first),
            'first_contact_step_by_actor':first,'direct_contact_events':contacts,
            'mean_change_during_direct_seed_contact':statistics.mean(changes) if changes else None,
            'warning':'Model-reported change at scheduled contacts; exposure is not verified information transmission, causality, behavioral compliance, or a real social norm.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('world');p.add_argument('--output',required=True);a=p.parse_args()
    result=analyze(a.world)
    with Path(a.output).open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result))
