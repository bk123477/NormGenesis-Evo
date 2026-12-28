"""User-run Brev pilot: each world is backed up and verified before the next."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import shlex
import shutil
import time
import uuid
from scripts.cloud import backup,full_study,launch,run
from scripts.extra.suite import stop_instance

ROOT=Path(__file__).resolve().parents[2]
STAGE=Path('outputs/world-transfer/nge-world-v2')
REMOTE='/home/ubuntu/workspace/nge-evo/nge-world-v2'
MODELS=('qwen35-4b','olmo3-7b')
SEEDS=(41,42)
CONDITIONS=('full','memory_only')


def prepare():
    source={'scripts/review_upgrade/world.py':Path('scripts/review_upgrade/world.py'),
            'configs/world-pilot.json':Path('configs/review_upgrade/world-pilot.json'),
            'configs/world-us.json':Path('configs/review_upgrade/world-us.json'),
            'configs/world-cn.json':Path('configs/review_upgrade/world-cn.json')}
    for country in ('kr','us','cn'):
        for split in ('train','test'):
            name=f'configs/world-{country}-{split}.json'
            source[name]=Path('configs/review_upgrade')/Path(name).name
    manifest={name:run.sha(path) for name,path in source.items()}
    if STAGE.exists():
        if json.loads((STAGE/'bundle.json').read_text())!=manifest or any(run.sha(STAGE/name)!=h for name,h in manifest.items()):
            raise ValueError('World bundle changed; preserve it and use a new version')
        return
    temp=STAGE.with_name(STAGE.name+'.incomplete.'+uuid.uuid4().hex);temp.mkdir(parents=True,mode=0o700)
    for name,path in source.items():
        dest=temp/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
    (temp/'bundle.json').write_text(json.dumps(manifest,indent=2)+'\n');temp.rename(STAGE)


def completed(path,config,base_hash):
    if not path.exists():return False
    backup.verify(path)
    report=json.loads((path/'summary.json').read_text())
    from scripts.review_upgrade.world import canonical
    import hashlib
    c={**config,'model_manifest_sha256':base_hash};pair=hashlib.sha256(canonical({k:v for k,v in c.items() if k!='condition'}).encode()).hexdigest()
    if (report['condition'],report['world_seed'],report['pair_fingerprint'])!=(c['condition'],c['seed'],pair):raise ValueError('Backup does not match world setup')
    expected=hashlib.sha256(canonical({'config':c,'code_sha256':run.sha(STAGE/'scripts/review_upgrade/world.py')}).encode()).hexdigest()
    with sqlite3.connect(f'file:{(path/"world.sqlite").resolve()}?mode=ro',uri=True) as db:
        fingerprint=db.execute("SELECT value FROM meta WHERE key='fingerprint'").fetchone()
    if fingerprint is None or fingerprint[0]!=expected:raise ValueError('Backup code fingerprint mismatch')
    return True


def execute(instance,rate,model,config,base_hash,dest,active=False,deadline=None,resident=None):
    if completed(dest,config,base_hash):print(f'검증된 기존 world 재사용: {dest}',flush=True);return
    launch.previous_cost(launch.LEDGER)
    seconds=1800
    if deadline is not None:seconds=min(seconds,int(deadline-time.time()))
    if seconds<300:raise RuntimeError('남은 계획 예산이 파일럿 실행에 부족합니다')
    if not active:full_study.require_stopped(instance)
    start=time.time();status='unconfirmed';error=None;copied=False
    family=config.get('family_id','unspecified')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',family):raise ValueError('Invalid family ID')
    tag=f'{model}-{family}-{config["condition"]}-{config["seed"]}'
    try:
        if not active:
            launch.run('brev','start',instance,timeout=600);launch.run('brev','refresh',timeout=180);launch.prepare_remote(instance)
            launch.run('brev','copy',STAGE,f'{instance}:/home/ubuntu/workspace/nge-evo/',timeout=1200)
        copied=True
        cfg=shlex.quote(json.dumps(config,ensure_ascii=False));remote_base=f'/home/ubuntu/workspace/nge-evo/nge-bundle-v1/outputs/cloud-model/{model}'
        program=(f'cd {REMOTE} && mkdir -p configs outputs && printf %s {cfg} > configs/{tag}.json && '
                 f'PYTHONPATH=/home/ubuntu/workspace/nge-evo/nge-bundle-v1 timeout {seconds} '
                 f'/home/ubuntu/workspace/nge-evo/nge-bundle-v1/.cloud-venv/bin/python -u scripts/review_upgrade/world.py '
                 f'--config configs/{tag}.json --base {remote_base} --expected-base-manifest-sha256 {base_hash} --output outputs/{tag}')
        if resident is None:launch.remote(instance,program,timeout=seconds+150)
        else:resident.run(config,f'outputs/{tag}',seconds)
    except BaseException as exc:error=exc
    finally:
        if copied:
            try:
                launch.remote(instance,f'cd {REMOTE} && PYTHONPATH=/home/ubuntu/workspace/nge-evo/nge-bundle-v1 python3 -m scripts.cloud.backup create outputs/{tag}',timeout=1800)
                incoming=dest.parent/(dest.name+'.incoming.'+uuid.uuid4().hex);incoming.mkdir(parents=True,mode=0o700)
                launch.run('brev','copy',f'{instance}:{REMOTE}/outputs/{tag}',incoming,timeout=3600)
                copy=incoming/tag;backup.verify(copy)
                if error is not None:
                    print(f'미완료 백업 보존: {copy}',flush=True)
                elif not (copy/'summary.json').is_file():
                    raise RuntimeError(f'완료 요약 없는 백업 보존: {copy}')
                else:
                    if dest.exists():raise ValueError('Existing local world backup would be overwritten')
                    copy.rename(dest)
                    print(f'검증된 백업: {dest}',flush=True)
            except Exception as exc:
                print(f'백업 실패: {exc}',flush=True)
                if error is None:error=exc
        if not active:
            try:stop_instance(instance);status='stopped'
            except Exception as exc:
                print(f'중지 미확인: {exc}. 콘솔 확인 필요.',flush=True)
                if error is None:error=exc
            record={'instance':instance,'hourly_usd':rate,'start_unix':start,'end_unix':time.time(),
                    'estimated_usd':rate*(time.time()-start)/3600,'state':status,'model':'world-'+tag,'pilot':True,'backup':str(dest) if dest.exists() else None}
            with launch.LEDGER.open('a') as f:f.write(json.dumps(record)+'\n')
    if error is not None:raise error
    if not completed(dest,config,base_hash):raise RuntimeError('완료된 백업이 없습니다')


def main(instance,rate,design='pilot'):
    os.chdir(ROOT)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*',instance) or not math.isfinite(rate) or rate<=0:raise ValueError('Invalid instance or rate')
    with Path('outputs/cloud-results/.suite.lock').open('a') as suite,Path('outputs/cloud-results/.launch.lock').open('a') as gpu:
        fcntl.flock(suite,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare()
        if design not in ('pilot','full','dataset'):raise ValueError('Invalid design')
        files=(['world-pilot.json'] if design=='pilot' else ['world-pilot.json','world-us.json','world-cn.json'] if design=='full'
               else [f'world-{country}-{split}.json' for split in ('train','test') for country in ('kr','us','cn')])
        configs=[json.loads((Path('configs/review_upgrade')/name).read_text()) for name in files]
        seeds=SEEDS if design=='pilot' else (41,42,43)
        all_conditions=('full','memory_only','static','shuffled_history','no_interaction')
        jobs=[(m,s,c,config) for config in configs for m in MODELS for s in seeds
              for c in (CONDITIONS if design=='pilot' or (design=='dataset' and config['split']=='train') else all_conditions)]
        for i,(model,seed,condition,config) in enumerate(jobs,1):
            print(f'[사회 {design} {i}/{len(jobs)}] {model} {config["country"]} seed={seed} {condition}',flush=True)
            prior=full_study.existing_backup(model,False,Path('outputs/cloud-transfer/nge-bundle-v1/bundle-manifest.json'))
            if prior is None:raise ValueError('Verified prior model backup required')
            meta=json.loads((prior/'models/evo/training-manifest.json').read_text());base_hash=meta['base_manifest_sha256']
            if not re.fullmatch(r'[a-f0-9]{64}',base_hash):raise ValueError('Invalid base manifest hash')
            cfg={**config,'seed':seed,'condition':condition}
            family=config.get('family_id','unspecified')
            if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',family):raise ValueError('Invalid family ID')
            dest=Path('outputs/world-results')/f'{model}-{family}-{condition}-{seed}'
            execute(instance,rate,model,cfg,base_hash,dest)
    print('사회 파일럿 백업 완료. 인간 및 행동 준수 평가는 별도입니다.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('instance');p.add_argument('hourly_usd',type=float);p.add_argument('--design',choices=['pilot','full','dataset'],default='pilot');a=p.parse_args();main(a.instance,a.hourly_usd,a.design)
