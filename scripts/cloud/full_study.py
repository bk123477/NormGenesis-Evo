"""User-run GPU study and local judging, with resumable verified backups."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import uuid

from scripts.cloud import compare_models,finish,launch,prepare,run


MODELS=('qwen35-4b','qwen35-2b','qwen35-9b','olmo3-7b')


def require_stopped(instance):
    result=subprocess.run(['brev','ls','--json'],check=True,capture_output=True,text=True,timeout=30)
    matches=[row for row in (json.loads(result.stdout) or []) if row.get('name')==instance]
    if len(matches)!=1 or str(matches[0].get('status','')).upper()!='STOPPED':
        raise RuntimeError('The selected instance must be uniquely identified and STOPPED before the suite starts it')


def existing_backup(model,matched,bundle):
    if not launch.LEDGER.exists():return None
    cfg=json.loads(Path('configs/cloud/a100-study.json').read_text())
    cfg.update(json.loads(Path('configs/cloud/models.json').read_text())[model])
    gold=Path('outputs/pipeline-v1/socialdial-evalset/gold.jsonl')
    records=[json.loads(line) for line in launch.LEDGER.read_text().splitlines() if line.strip()]
    for row in reversed(records):
        if row.get('state')!='stopped' or row.get('pilot') or row.get('model')!=model or bool(row.get('matched'))!=matched or not row.get('backup'):
            continue
        path=Path(row['backup'])
        if not (path/'complete.json').is_file():continue
        manifest=json.loads((path/'backup-manifest.json').read_text())['files']
        for relative,digest in manifest.items():
            p=Path(relative)
            if p.is_absolute() or '..' in p.parts or not (path/p).is_file() or run.sha(path/p)!=digest:
                raise ValueError(f'Existing backup is incomplete or changed: {path/p}')
        done=json.loads((path/'complete.json').read_text())
        if (done.get('status')!='gpu_predictions_complete' or done.get('model')!=cfg['model_id'] or
            done.get('revision')!=cfg['model_revision'] or bool(done.get('experiment')=='matched')!=matched or
            done.get('socialdial_gold_sha256')!=run.sha(gold) or done.get('source_bundle_sha256')!=run.sha(bundle) or
            json.loads((path/'effective-config.json').read_text())!=cfg):
            raise ValueError(f'Completed backup has different inputs: {path}')
        return path
    return None


def main(instance,rate):
    os.chdir(launch.ROOT)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*',instance) or not math.isfinite(rate) or rate<=0:
        raise ValueError('Invalid instance name or hourly rate')
    Path('outputs/cloud-results').mkdir(parents=True,exist_ok=True)
    with Path('outputs/cloud-results/.suite.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another study suite is running') from None
        bundle=Path('outputs/cloud-transfer/nge-bundle-v1')
        prepare.prepare(bundle)
        launch.previous_cost(launch.LEDGER)
        paths=[]
        for model,matched in [(m,False) for m in MODELS]+[('qwen35-4b',True)]:
            backup=existing_backup(model,matched,bundle/'bundle-manifest.json')
            if backup is None:
                if 25.0-launch.previous_cost(launch.LEDGER)<.5:
                    raise RuntimeError('Local compute allowance exhausted; inspect Brev billing before restarting')
                require_stopped(instance)
                try:
                    launch.run('brev','start',instance,timeout=600)
                except BaseException:
                    try:
                        launch.run('brev','stop',instance,timeout=300);launch.wait_stopped(instance)
                    except Exception as exc:
                        print(f'중지 확인 실패: {exc}. Brev 콘솔에서 확인하세요.',flush=True)
                    raise
                backup=launch.launch(instance,rate,model=model,matched=matched)
            else:print(f'완료된 백업 재사용: {backup}',flush=True)
            paths.append(backup)
        report=compare_models.analyze(paths[:-1])
        report_path=Path('outputs/cloud-results/full-study-model-sensitivity.json')
        if report_path.exists():
            if json.loads(report_path.read_text())!=report:raise ValueError(f'Existing cross-model report differs: {report_path}')
        else:
            temporary=report_path.with_name(report_path.name+'.'+uuid.uuid4().hex+'.tmp')
            temporary.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
            temporary.replace(report_path)
        for backup in paths:
            finish.finish(backup,workers=4,human_only=True)
        for backup in paths:
            finish.finish(backup,workers=4)
        print('GPU 및 자동 평가 완료. 사람 평가는 별도입니다.',flush=True)
        for backup in paths:print(f'결과: {backup}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('instance');parser.add_argument('hourly_usd',type=float)
    args=parser.parse_args();main(args.instance,args.hourly_usd)
