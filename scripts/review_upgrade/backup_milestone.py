"""Record verified local backups after USD30 of estimated new GPU use."""
import json
from pathlib import Path
import time
import uuid
from scripts.cloud import backup,launch,run

ROOT=Path('outputs/review-upgrade')
BASELINE=ROOT/'brev-backup-baseline-v1.json'
MILESTONE=ROOT/'brev-backup-milestone-v1.json'


def initialize():
    ROOT.mkdir(parents=True,exist_ok=True)
    if not BASELINE.exists():
        data={'baseline_usd':launch.previous_cost(launch.LEDGER),'threshold_usd':30,'created_unix':time.time()}
        with BASELINE.open('x') as f:json.dump(data,f,indent=2)
    return json.loads(BASELINE.read_text())


def check(active_usd=0):
    baseline=initialize()
    if MILESTONE.exists():return
    used=launch.previous_cost(launch.LEDGER)+active_usd-baseline['baseline_usd']
    if used<baseline['threshold_usd']:return
    roots=[]
    for parent in ('outputs/world-results','outputs/world-training-results','outputs/world-eval-results'):
        p=Path(parent)
        if not p.exists():continue
        for manifest in sorted(p.rglob('backup-manifest.json')):
            child=manifest.parent
            backup.verify(child);roots.append({'path':str(child),'manifest_sha256':run.sha(manifest)})
    if not roots:raise RuntimeError('USD30 milestone reached but no verified local backups exist')
    data={'estimated_new_usd':used,'baseline':baseline,'verified_backups':roots,'recorded_unix':time.time(),
          'warning':'Local estimate only; GPU is not stopped by this milestone and provider charges may differ.'}
    temp=MILESTONE.with_name(MILESTONE.name+'.incomplete.'+uuid.uuid4().hex)
    temp.write_text(json.dumps(data,indent=2)+'\n');temp.rename(MILESTONE)
    print(f'추가 추정 ${used:.2f}: 세계·학습·추론 로컬 백업 {len(roots)}개 검증 완료. 실험은 계속됩니다.',flush=True)
