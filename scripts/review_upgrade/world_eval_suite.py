"""Evaluate verified world-trained cohorts on fixed AI-authored transfer cases."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import time
import uuid
from scripts.cloud import backup,full_study,launch,run
from scripts.extra.suite import stop_instance
from scripts.review_upgrade import world_train_suite

ROOT=Path(__file__).resolve().parents[2]
STAGE=Path('outputs/world-eval-transfer/nge-world-eval-v1')
REMOTE='/home/ubuntu/workspace/nge-evo/nge-world-eval-v1'
CASES=Path('outputs/review-upgrade/ai-pilot-v3')
MODELS=('qwen35-4b','olmo3-7b');SEEDS=(41,42)


def prepare():
    source={'scripts/review_upgrade/world_infer.py':Path('scripts/review_upgrade/world_infer.py'),
            'cases/contexts.jsonl':CASES/'contexts.jsonl','cases/manifest.json':CASES/'manifest.json'}
    manifest={name:run.sha(path) for name,path in source.items()}
    if STAGE.exists():
        if json.loads((STAGE/'bundle.json').read_text())!=manifest or any(run.sha(STAGE/n)!=h for n,h in manifest.items()):raise ValueError('Evaluation bundle changed')
        return
    temp=STAGE.with_name(STAGE.name+'.incomplete.'+uuid.uuid4().hex);temp.mkdir(parents=True,mode=0o700)
    for name,path in source.items():
        dest=temp/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
    (temp/'bundle.json').write_text(json.dumps(manifest,indent=2)+'\n');temp.rename(STAGE)


def variants(seed):
    result=[('full-history','full','history','history'),('full-no-history','full','no_history','history'),
            ('memory-history','memory_only','history','history'),('full-no-input-history','full','history','no_history'),
            ('full-retrieved-history','full','history','retrieved_history'),('full-oracle-history','full','history','relevant_history')]
    if seed==SEEDS[0]:result.extend([('base-history','full','base','history'),('base-no-input-history','full','base','no_history'),
                                     ('base-retrieved-history','full','base','retrieved_history'),('base-oracle-history','full','base','relevant_history')])
    return result


def completed(path,model,seed,base_hash,cohorts):
    if not path.exists():return False
    backup.verify(path);done=json.loads((path/'complete.json').read_text())
    expected={'model':model,'seed':seed,'base_manifest_sha256':base_hash,'bundle_sha256':run.sha(STAGE/'bundle.json'),'status':'world_eval_complete'}
    if done!=expected:raise ValueError('Evaluation backup mismatch')
    for name,condition,view,input_view in variants(seed):
        folder=path/name;info=json.loads((folder/'manifest.json').read_text());done_row=json.loads((folder/'complete.json').read_text())
        if (info['base_manifest_sha256']!=base_hash or info['contexts_sha256']!=run.sha(STAGE/'cases/contexts.jsonl')
            or info['origin_manifest_sha256']!=run.sha(STAGE/'cases/manifest.json')
            or info['training_backup_sha256']!=run.sha(cohorts[condition]/'backup-manifest.json')
            or info['training_view']!=view or info['input_view']!=input_view or (view!='base' and info['training_seed']!=seed)
            or done_row['predictions_sha256']!=run.sha(folder/'predictions.jsonl')):raise ValueError('Evaluation provenance mismatch')
        from scripts.review_upgrade.world_infer import read_index,retrieve
        expected_cases=read_index(STAGE/'cases/contexts.jsonl');predictions=read_index(folder/'predictions.jsonl')
        if predictions.keys()!=expected_cases.keys() or done_row['items']!=len(expected_cases):raise ValueError('Evaluation item coverage mismatch')
        if input_view=='retrieved_history':
            for item,case in expected_cases.items():
                expected=retrieve(case['history_segments'],case['current'])==case['relevant_history']
                if type(predictions[item].get('retrieved_matches_ai_oracle')) is not bool or predictions[item]['retrieved_matches_ai_oracle']!=expected:raise ValueError('Retrieval audit mismatch')
    return True


def execute(instance,rate,model,seed,base_hash,cohorts,dest):
    if completed(dest,model,seed,base_hash,cohorts):print(f'기존 평가 백업 재사용: {dest}',flush=True);return
    launch.previous_cost(launch.LEDGER)
    seconds=3600
    if seconds<300:raise RuntimeError('남은 계획 예산 부족')
    full_study.require_stopped(instance);started=time.time();status='unconfirmed';error=None;copied=False
    tag=f'{model}-{seed}';out=f'outputs/{tag}';base=f'/home/ubuntu/workspace/nge-evo/nge-bundle-v1/outputs/cloud-model/{model}'
    old='/home/ubuntu/workspace/nge-evo/nge-bundle-v1';train='/home/ubuntu/workspace/nge-evo/nge-world-train-v1'
    try:
        launch.run('brev','start',instance,timeout=600);launch.run('brev','refresh',timeout=180);launch.prepare_remote(instance)
        launch.run('brev','copy',STAGE,'{0}:/home/ubuntu/workspace/nge-evo/'.format(instance),timeout=1200);copied=True
        program=f'cd {REMOTE} && mkdir -p {out} && '
        for condition in ('full','memory_only'):
            cohort=f'{train}/outputs/{model}-{condition}';h=run.sha(cohorts[condition]/'backup-manifest.json')
            program+=(f'test "$(sha256sum {cohort}/backup-manifest.json | cut -d" " -f1)" = {h} && '
                      f'PYTHONPATH={old} python3 -m scripts.cloud.backup verify {cohort} && ')
        for name,condition,view,input_view in variants(seed):
            program+=(f'PYTHONPATH={old} {old}/.cloud-venv/bin/python -u scripts/review_upgrade/world_infer.py '
                      f'--contexts cases/contexts.jsonl --base {base} --cohort {train}/outputs/{model}-{condition} '
                      f'--view {view} --seed {seed} --input-view {input_view} --output {out}/{name} && ')
        done={'model':model,'seed':seed,'base_manifest_sha256':base_hash,'bundle_sha256':run.sha(STAGE/'bundle.json'),'status':'world_eval_complete'}
        program+=f'printf %s {shlex.quote(json.dumps(done))} > {out}/complete.json'
        launch.remote(instance,f'timeout {seconds} bash -c {shlex.quote(program)}',timeout=seconds+150)
    except BaseException as exc:error=exc
    finally:
        if copied:
            try:
                launch.remote(instance,f'cd {REMOTE} && PYTHONPATH={old} python3 -m scripts.cloud.backup create {out}',timeout=1800)
                incoming=dest.parent/(dest.name+'.incoming.'+uuid.uuid4().hex);incoming.mkdir(parents=True,mode=0o700)
                launch.run('brev','copy',f'{instance}:{REMOTE}/{out}',incoming,timeout=3600);local=incoming/tag;backup.verify(local)
                if error is not None:print(f'미완료 평가 백업: {local}',flush=True)
                elif not (local/'complete.json').is_file():raise ValueError('Evaluation completion missing')
                else:
                    if dest.exists():raise ValueError('Existing evaluation backup would be overwritten')
                    local.rename(dest);print(f'검증된 평가 백업: {dest}',flush=True)
            except Exception as exc:
                print(f'평가 백업 실패: {exc}',flush=True)
                if error is None:error=exc
        try:stop_instance(instance);status='stopped'
        except Exception as exc:
            print(f'중지 확인 실패: {exc}',flush=True)
            if error is None:error=exc
        record={'instance':instance,'hourly_usd':rate,'start_unix':started,'end_unix':time.time(),
                'estimated_usd':rate*(time.time()-started)/3600,'state':status,'model':'world-eval-'+tag,'pilot':True,'backup':str(dest) if dest.exists() else None}
        with launch.LEDGER.open('a') as f:f.write(json.dumps(record)+'\n')
        if status=='stopped':
            from scripts.review_upgrade import backup_milestone
            backup_milestone.check()
    if error is not None:raise error
    if not completed(dest,model,seed,base_hash,cohorts):raise RuntimeError('Evaluation backup verification failed')


def main(instance,rate):
    os.chdir(ROOT)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*',instance) or not math.isfinite(rate) or rate<=0:raise ValueError('Invalid instance or rate')
    with Path('outputs/cloud-results/.suite.lock').open('a') as a,Path('outputs/cloud-results/.launch.lock').open('a') as b:
        fcntl.flock(a,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(b,fcntl.LOCK_EX|fcntl.LOCK_NB)
        from scripts.review_upgrade import world_data_suite
        world_data_suite.prepare(world_train_suite.DATA)
        world_train_suite.prepare();prepare();jobs=[(m,s) for m in MODELS for s in SEEDS]
        for i,(model,seed) in enumerate(jobs,1):
            print(f'[AI 전이 추론 {i}/{len(jobs)}] {model} seed={seed}',flush=True)
            prior=full_study.existing_backup(model,False,Path('outputs/cloud-transfer/nge-bundle-v1/bundle-manifest.json'))
            if prior is None:raise ValueError('Prior verified base backup required')
            base_hash=json.loads((prior/'models/evo/training-manifest.json').read_text())['base_manifest_sha256']
            if not re.fullmatch(r'[a-f0-9]{64}',base_hash):raise ValueError('Invalid base fingerprint')
            cohorts={condition:Path('outputs/world-training-results')/f'{model}-{condition}' for condition in ('full','memory_only')}
            for condition,path in cohorts.items():
                if not world_train_suite.completed(path,model,condition,base_hash):raise ValueError('Completed training backups required')
            execute(instance,rate,model,seed,base_hash,cohorts,Path('outputs/world-eval-results')/f'{model}-{seed}')
        from scripts.review_upgrade import retrieval_audit
        retrieval_audit.prepare([Path('outputs/world-eval-results')/f'{m}-{s}' for m,s in jobs],CASES/'contexts.jsonl',Path('outputs/review-upgrade/retrieval-audit-v1'))
    print('AI 작성 전이 문항 추론 백업 완료. AI judge 평가는 별도입니다.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('instance');p.add_argument('hourly_usd',type=float);a=p.parse_args();main(a.instance,a.hourly_usd)
