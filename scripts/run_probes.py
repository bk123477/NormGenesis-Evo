"""Run pre/post/state/history probes for every completed test full-condition job."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import uuid
import normgenesis.core as core
import normgenesis.evaluation as evaluation
from normgenesis.backend import Backend
from scripts import resilience

ROOT=Path(__file__).resolve().parents[1]


class ProbeBackend(Backend):
    def call(self, kind, payload, instruction):
        if kind != 'probe':
            return super().call(kind,payload,instruction)
        result,_=resilience.checked_call(core.checked_call,super(),kind,payload,instruction,core.validate_turn)
        return result


def execute(study,output,workers=4):
    os.chdir(ROOT)
    for line in (ROOT/'.env').read_text().splitlines():
        k,sep,v=line.partition('=')
        if sep and k in {'NGE_API_KEY','NGE_BASE_URL','NGE_JUDGE_API_KEY','NGE_JUDGE_BASE_URL'}:os.environ[k]=v
    study=Path(study);jobs=[j for j in json.loads((study/'study-manifest.json').read_text())['jobs'] if j['split']=='test' and j['condition']=='evo']
    if not jobs:raise ValueError('No test full-condition jobs')
    for job in jobs:
        db=Path(job['output'])/'run.sqlite'
        if not db.exists() or len(core.events(job['output']))!=2:raise ValueError(f"Incomplete test job: {job['family']}")
    dest=Path(output);dest.mkdir(parents=True,exist_ok=True)
    def process(job):
        path=dest/f"{job['family']}-model{job['model_index']}.jsonl"
        if path.exists():
            lines=[x for x in path.read_text().splitlines() if x.strip()]
            try:rows=[json.loads(x) for x in lines]
            except json.JSONDecodeError:
                # A terminated final write may leave one truncated JSON line.
                rows=[json.loads(x) for x in lines[:-1]]
                if len(lines)>16:raise ValueError(f'Unexpected probe output: {path}') from None
            if len(rows)>16 or len({r['id'] for r in rows})!=len(rows):raise ValueError(f'Invalid probe output: {path}')
            if len(rows)<16:
                path.rename(path.with_name(path.name+'.partial.'+uuid.uuid4().hex))
        if not path.exists():
            evaluation.probes(job['output'],path)
        return path.name
    with (study/'.study.lock').open('a') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('이미 다른 본 실험 프로세스가 실행 중입니다') from None
        previous=evaluation.Backend;evaluation.Backend=ProbeBackend
        iterator=resilience.parallel_map(process,jobs,workers)
        try:
            for index,name in enumerate(iterator,1):
                print(f'probes {index}/{len(jobs)} {name}',flush=True)
        finally:
            iterator.close()
            evaluation.Backend=previous

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study');p.add_argument('output');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if not 1<=a.workers<=8:p.error('workers must be between 1 and 8')
    execute(a.study,a.output,a.workers)
