"""Run matched-view world LoRA training on Brev with per-cohort backups."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
import uuid
from scripts.cloud import backup,full_study,launch,run
from scripts.extra.suite import stop_instance

ROOT=Path(__file__).resolve().parents[2]
STAGE=Path('outputs/world-train-transfer/nge-world-train-v1')
REMOTE='/home/ubuntu/workspace/nge-evo/nge-world-train-v1'
DATA=Path('outputs/review-upgrade/world-dataset-v1')
MODELS=('qwen35-4b','olmo3-7b')
CONDITIONS=('full','memory_only')
SEEDS=(41,42)
VIEWS=('history','no_history')


def prepare():
    backup.verify(DATA)
    source={'scripts/review_upgrade/world_train.py':Path('scripts/review_upgrade/world_train.py'),
            'configs/cloud/a100-study.json':Path('configs/cloud/a100-study.json')}
    for p in DATA.rglob('*'):
        if p.is_symlink():raise ValueError('Symlink in dataset package')
        if p.is_file() and p.name!='.run.lock':source[str(Path('data')/p.relative_to(DATA))]=p
    manifest={name:run.sha(path) for name,path in source.items()}
    if STAGE.exists():
        if json.loads((STAGE/'bundle.json').read_text())!=manifest or any(run.sha(STAGE/n)!=h for n,h in manifest.items()):
            raise ValueError('Training bundle changed; use a new version')
        return
    temp=STAGE.with_name(STAGE.name+'.incomplete.'+uuid.uuid4().hex);temp.mkdir(parents=True,mode=0o700)
    for name,path in source.items():
        dest=temp/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
    (temp/'bundle.json').write_text(json.dumps(manifest,indent=2)+'\n');temp.rename(STAGE)


def completed(path,model,condition,base_hash):
    if not path.exists():return False
    backup.verify(path)
    done=json.loads((path/'complete.json').read_text())
    if done!={'model':model,'condition':condition,'base_manifest_sha256':base_hash,'bundle_sha256':run.sha(STAGE/'bundle.json'),'status':'world_training_complete'}:
        raise ValueError('Completed training backup differs from plan')
    selection=json.loads((path/'selection/manifest.json').read_text())
    if selection['base_manifest_sha256']!=base_hash or selection['source_export_sha256']!=run.sha(STAGE/'data'/f'{model}-{condition}'/'manifest.json'):
        raise ValueError('Selection source or model differs')
    for name,digest in selection['data_sha256'].items():
        if run.sha(path/'selection'/name)!=digest:raise ValueError('Selection data changed')
    for view in VIEWS:
        for seed in SEEDS:
            sub=path/f'{view}-{seed}'
            report=json.loads((sub/'data_budget.json').read_text())
            manifest=json.loads((sub/'training-manifest.json').read_text())
            if (report['selection_audit']['selected_ids_sha256']!=selection['selected_ids_sha256'] or manifest['config']['seed']!=seed
                or manifest['base_manifest_sha256']!=base_hash or manifest['dataset_sha256']!=selection['data_sha256'][f'{view}.jsonl']):
                raise ValueError('Matched training IDs or seed differ')
            if not (sub/'adapter_model.safetensors').is_file():raise ValueError('Adapter missing')
    return True


def execute(instance,rate,model,condition,base_hash,dest):
    if completed(dest,model,condition,base_hash):print(f'검증된 학습 백업 재사용: {dest}',flush=True);return
    launch.previous_cost(launch.LEDGER)
    seconds=3600
    if seconds<300:raise RuntimeError('남은 계획 예산이 부족합니다')
    full_study.require_stopped(instance);started=time.time();status='unconfirmed';error=None;copied=False
    tag=f'{model}-{condition}';cohort=f'outputs/{tag}';base=f'/home/ubuntu/workspace/nge-evo/nge-bundle-v1/outputs/cloud-model/{model}'
    python='/home/ubuntu/workspace/nge-evo/nge-bundle-v1/.cloud-venv/bin/python'
    try:
        launch.run('brev','start',instance,timeout=600);launch.run('brev','refresh',timeout=180);launch.prepare_remote(instance)
        launch.run('brev','copy',STAGE,f'{instance}:/home/ubuntu/workspace/nge-evo/',timeout=1200);copied=True
        program=(f'cd {REMOTE} && test "$(sha256sum {base}/nge-model-manifest.json | cut -d" " -f1)" = {base_hash} && mkdir -p {cohort} && '
            f'if [ -d {cohort}/selection ] && [ ! -f {cohort}/selection/manifest.json ]; then '
            f'mv {cohort}/selection {cohort}/selection.incomplete.$(date +%s).$$; fi && '
            f'if [ ! -f {cohort}/selection/manifest.json ]; then '
            f'PYTHONPATH=/home/ubuntu/workspace/nge-evo/nge-bundle-v1 {python} scripts/review_upgrade/world_train.py select '
            f'--export data/{tag} --base {base} --output {cohort}/selection; fi && ')
        for view in VIEWS:
            for seed in SEEDS:
                program+=(f'PYTHONPATH=/home/ubuntu/workspace/nge-evo/nge-bundle-v1 {python} scripts/review_upgrade/world_train.py train '
                          f'--selection {cohort}/selection --base {base} --view {view} --seed {seed} --output {cohort}/{view}-{seed} && ')
        done={'model':model,'condition':condition,'base_manifest_sha256':base_hash,'bundle_sha256':run.sha(STAGE/'bundle.json'),'status':'world_training_complete'}
        import shlex
        program+=f'printf %s {shlex.quote(json.dumps(done))} > {cohort}/complete.json'
        launch.remote(instance,f'timeout {seconds} bash -c {shlex.quote(program)}',timeout=seconds+150)
    except BaseException as exc:error=exc
    finally:
        if copied:
            try:
                launch.remote(instance,f'cd {REMOTE} && PYTHONPATH=/home/ubuntu/workspace/nge-evo/nge-bundle-v1 python3 -m scripts.cloud.backup create {cohort}',timeout=1800)
                incoming=dest.parent/(dest.name+'.incoming.'+uuid.uuid4().hex);incoming.mkdir(parents=True,mode=0o700)
                launch.run('brev','copy',f'{instance}:{REMOTE}/{cohort}',incoming,timeout=3600)
                copied_path=incoming/tag;backup.verify(copied_path)
                if error is not None:print(f'미완료 학습 백업 보존: {copied_path}',flush=True)
                elif not (copied_path/'complete.json').is_file():raise RuntimeError('완료 표시 없는 학습 백업')
                else:
                    if dest.exists():raise ValueError('Existing local training backup would be overwritten')
                    copied_path.rename(dest);print(f'검증된 학습 백업: {dest}',flush=True)
            except Exception as exc:
                print(f'학습 백업 실패: {exc}',flush=True)
                if error is None:error=exc
        try:stop_instance(instance);status='stopped'
        except Exception as exc:
            print(f'인스턴스 중지 확인 실패: {exc}',flush=True)
            if error is None:error=exc
        record={'instance':instance,'hourly_usd':rate,'start_unix':started,'end_unix':time.time(),
                'estimated_usd':rate*(time.time()-started)/3600,'state':status,'model':'world-training-'+tag,'pilot':True,'backup':str(dest) if dest.exists() else None}
        with launch.LEDGER.open('a') as f:f.write(json.dumps(record)+'\n')
        if status=='stopped':
            from scripts.review_upgrade import backup_milestone
            backup_milestone.check()
    if error is not None:raise error
    if not completed(dest,model,condition,base_hash):raise RuntimeError('학습 백업 검증 실패')


def main(instance,rate):
    os.chdir(ROOT)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*',instance) or not math.isfinite(rate) or rate<=0:raise ValueError('Invalid instance or rate')
    with Path('outputs/cloud-results/.suite.lock').open('a') as a,Path('outputs/cloud-results/.launch.lock').open('a') as b:
        fcntl.flock(a,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(b,fcntl.LOCK_EX|fcntl.LOCK_NB)
        from scripts.review_upgrade import world_data_suite
        world_data_suite.prepare(DATA)
        prepare();jobs=[(m,c) for m in MODELS for c in CONDITIONS]
        for i,(model,condition) in enumerate(jobs,1):
            print(f'[세계 학습 {i}/{len(jobs)}] {model} {condition}',flush=True)
            prior=full_study.existing_backup(model,False,Path('outputs/cloud-transfer/nge-bundle-v1/bundle-manifest.json'))
            if prior is None:raise ValueError('Verified base model backup required')
            h=json.loads((prior/'models/evo/training-manifest.json').read_text())['base_manifest_sha256']
            if not re.fullmatch(r'[a-f0-9]{64}',h):raise ValueError('Invalid model fingerprint')
            execute(instance,rate,model,condition,h,Path('outputs/world-training-results')/f'{model}-{condition}')
    print('세계 학습 묶음 백업 완료. 추론 및 AI 평가는 별도입니다.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('instance');p.add_argument('hourly_usd',type=float);a=p.parse_args();main(a.instance,a.hourly_usd)
