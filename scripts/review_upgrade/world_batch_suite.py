"""Sequential worlds in one GPU session, verifying each local backup."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import time
from scripts.cloud import full_study,launch
from scripts.extra.suite import stop_instance
from scripts.review_upgrade import world_suite as world
from scripts.review_upgrade.world_resident import Resident
from scripts.cloud.run import sha


def jobs():
    result=[]
    for split in ('train','test'):
        for country in ('kr','us','cn'):
            cfg=json.loads(Path(f'configs/review_upgrade/world-{country}-{split}.json').read_text())
            for model in world.MODELS:
                for seed in (41,42,43):
                    for condition in (world.CONDITIONS if split=='train' else ('full','memory_only','static','shuffled_history','no_interaction')):
                        config={**cfg,'seed':seed,'condition':condition}
                        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',cfg['family_id']):raise ValueError('Invalid family ID')
                        result.append((model,config,Path('outputs/world-results')/f'{model}-{cfg["family_id"]}-{condition}-{seed}'))
    return sorted(result,key=lambda row:world.MODELS.index(row[0]))


def main(instance,rate):
    os.chdir(world.ROOT)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*',instance) or not math.isfinite(rate) or rate<=0:raise ValueError('Invalid instance or rate')
    with Path('outputs/cloud-results/.suite.lock').open('a') as a,Path('outputs/cloud-results/.launch.lock').open('a') as b:
        fcntl.flock(a,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(b,fcntl.LOCK_EX|fcntl.LOCK_NB)
        world.prepare();all_jobs=jobs();hashes={}
        for model in world.MODELS:
            prior=full_study.existing_backup(model,False,Path('outputs/cloud-transfer/nge-bundle-v1/bundle-manifest.json'))
            if prior is None:raise ValueError('Verified prior model backup required')
            h=json.loads((prior/'models/evo/training-manifest.json').read_text())['base_manifest_sha256']
            if not re.fullmatch(r'[a-f0-9]{64}',h):raise ValueError('Invalid model fingerprint')
            hashes[model]=h
        pending=[]
        for i,(model,cfg,dest) in enumerate(all_jobs,1):
            if world.completed(dest,cfg,hashes[model]):print(f'[{i}/{len(all_jobs)}] 검증된 기존 세계 재사용: {dest}',flush=True)
            else:pending.append((i,model,cfg,dest))
        if not pending:return
        launch.previous_cost(launch.LEDGER)
        from scripts.review_upgrade import backup_milestone
        backup_milestone.initialize();full_study.require_stopped(instance);started=time.time()
        state='unconfirmed';error=None;resident=None;loaded=None
        try:
            launch.run('brev','start',instance,timeout=600);launch.run('brev','refresh',timeout=180);launch.prepare_remote(instance)
            launch.run('brev','copy',world.STAGE,f'{instance}:/home/ubuntu/workspace/nge-evo/',timeout=1200)
            source=Path('scripts/review_upgrade/world_resident.py')
            worker=f'{world.REMOTE}/resident-{sha(source)}.py'
            launch.run('brev','copy',source,f'{instance}:{worker}',timeout=180)
            for i,model,cfg,dest in pending:
                if loaded!=model:
                    if resident is not None:resident.close();resident=None
                    print(f'GPU 모델 로드: {model} (해당 모델의 세계에 재사용)',flush=True)
                    resident=Resident(instance,model,hashes[model],worker,world.REMOTE);loaded=model
                print(f'[사회 dataset {i}/{len(all_jobs)}] {model} {cfg["country"]} seed={cfg["seed"]} {cfg["condition"]}',flush=True)
                world.execute(instance,rate,model,cfg,hashes[model],dest,active=True,resident=resident)
                backup_milestone.check(rate*(time.time()-started)/3600)
        except BaseException as exc:error=exc
        finally:
            if resident is not None:
                try:resident.close()
                except Exception as exc:
                    if error is None:error=exc
            try:stop_instance(instance);state='stopped'
            except Exception as exc:
                print(f'중지 미확인: {exc}. Brev 콘솔에서 즉시 확인하세요.',flush=True)
                if error is None:error=exc
            ended=time.time()
            record={'instance':instance,'hourly_usd':rate,'start_unix':started,'end_unix':ended,
                    'estimated_usd':rate*(ended-started)/3600,'state':state,'model':'world-batch','pilot':True,'backup':None,
                    'resident_worker_sha256':sha(Path('scripts/review_upgrade/world_resident.py'))}
            with launch.LEDGER.open('a') as f:f.write(json.dumps(record)+'\n')
            if state=='stopped':backup_milestone.check()
        if error is not None:raise error
    print('모든 사회 세계 로컬 백업 검증 및 GPU 중지 완료.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('instance');p.add_argument('hourly_usd',type=float);a=p.parse_args();main(a.instance,a.hourly_usd)
