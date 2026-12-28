"""Build a private, allowlisted GPU bundle without credentials or restricted NormAd data."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import uuid

ROOT=Path(__file__).resolve().parents[2]
FILES=[
    'configs/cloud/a100-study.json','configs/cloud/models.json',
    'scripts/cloud/__init__.py','scripts/cloud/learner.py','scripts/cloud/run.py','scripts/cloud/backup.py',
    'scripts/cloud/matched_run.py','scripts/cloud/match_conditions.py',
    'scripts/cloud/requirements.txt','scripts/cloud/bootstrap.sh',
    'scripts/train_sft.py','scripts/match_training_views.py','scripts/prepare_baseline.py',
    'scripts/prepare_context_free.py','scripts/audit_overlap.py','scripts/benchmarks/audit_test_leakage.py',
    'scripts/benchmarks/score_socialdial.py','scripts/benchmarks/judge_losona.py','scripts/resilience.py',
    'normgenesis/__init__.py','normgenesis/backend.py','normgenesis/core.py',
    'outputs/pipeline-v1/data/evo.full.jsonl','outputs/pipeline-v1/data/evo.no_history.jsonl',
    'outputs/pipeline-v1/data/no_update.full.jsonl','outputs/pipeline-v1/data/no_memory.full.jsonl',
    'outputs/pipeline-v1/data/static.full.jsonl','outputs/pipeline-v1/data/report.json',
    'outputs/pipeline-v1/socialdial-evalset/contexts.jsonl','outputs/pipeline-v1/socialdial-evalset/gold.jsonl',
    'outputs/benchmarks/losona-prepared-v1/naive.jsonl',
    'outputs/benchmarks/losona-prepared-v1/norm_informed.jsonl',
    'outputs/benchmarks/losona-prepared-v1/no_history.jsonl',
    'outputs/baselines/normgenesis-balanced-v2/baseline.jsonl',
    'outputs/benchmarks/normdial-balanced-v1/baseline.jsonl',
    'outputs/benchmarks/soda-balanced-v1/baseline.jsonl',
]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def prepare(destination,root=ROOT):
    root=Path(root);destination=Path(destination)
    progress=json.loads((root/'outputs/study/main-v2/progress.json').read_text())
    if progress.get('state')!='generation_complete':raise ValueError('Generation must finish before export')
    report=json.loads((root/'outputs/pipeline-v1/data/report.json').read_text())
    if report.get('training_jobs')!=288:raise ValueError('Expected all 288 training jobs')
    if any(not (root/f).is_file() for f in FILES):raise FileNotFoundError('A required bundle file is missing')
    if destination.exists():
        manifest_path=destination/'bundle-manifest.json'
        if not manifest_path.is_file():raise ValueError('Existing bundle is incomplete; choose a new path')
        existing=json.loads(manifest_path.read_text())['files']
        files={str(p.relative_to(destination)) for p in destination.rglob('*') if p.is_file()}
        if files!=set(existing)|{'bundle-manifest.json'}:
            raise ValueError('Unexpected bundle files; do not upload')
        if any(sha(destination/n)!=expected for n,expected in existing.items()):raise ValueError('Existing bundle contents changed')
        if set(existing)==set(FILES) and all(sha(root/n)==existing[n] for n in FILES):
            return {'files':len(existing),'destination':str(destination),'reused':True,'excluded':'API keys, NormAd, private human data'}
        preserved=destination.with_name(destination.name+'.previous.'+uuid.uuid4().hex)
        destination.rename(preserved)
        print(f'Previous bundle preserved: {preserved}',flush=True)
    destination.mkdir(parents=True,mode=0o700)
    manifest={}
    for name in FILES:
        source=root/name;target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target);manifest[name]=sha(target)
    (destination/'bundle-manifest.json').write_text(json.dumps({'files':manifest,'excluded':'API keys, NormAd, private human data'},indent=2)+'\n')
    return {'files':len(manifest),'destination':str(destination),'excluded':'API keys, NormAd, private human data'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('destination');a=p.parse_args();print(json.dumps(prepare(a.destination),ensure_ascii=False))
