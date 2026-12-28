"""Run on a dedicated stoppable Brev instance, back up, and stop it."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
REMOTE='/home/ubuntu/workspace/nge-evo/nge-bundle-v1'
LEDGER=Path('outputs/cloud-results/brev-budget.jsonl')


def run(*args,timeout=None):
    print('실행:',*map(str,args),flush=True)
    return subprocess.run(list(map(str,args)),check=True,timeout=timeout)


def remote(instance,command,timeout):
    return run('ssh','-o','BatchMode=yes','-o','ConnectTimeout=30',instance,command,timeout=timeout)


def prepare_remote(instance):
    deadline=time.monotonic()+180
    while True:
        try:
            return remote(instance,'mkdir -p /home/ubuntu/workspace/nge-evo',timeout=35)
        except subprocess.CalledProcessError as exc:
            if exc.returncode!=255 or time.monotonic()>=deadline:raise
            time.sleep(10)


def previous_cost(path):
    if not path.exists():return 0.0
    records=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    if any(r.get('state')!='stopped' for r in records):
        raise RuntimeError('Earlier Brev stop was not confirmed. Check billing and resolve the local ledger before starting again.')
    return sum(r['estimated_usd'] for r in records)


def wait_stopped(instance,timeout=120):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        try:
            result=subprocess.run(['brev','ls','--json'],check=True,capture_output=True,text=True,timeout=30)
            entries=json.loads(result.stdout) or []
            if any(x.get('name')==instance and str(x.get('status','')).upper()=='STOPPED' for x in entries):return
        except (subprocess.SubprocessError,ValueError):pass
        time.sleep(5)
    raise RuntimeError('Stop was requested but STOPPED state was not confirmed')


def launch(instance,rate,pilot=False,model='qwen35-4b',matched=False):
    os.chdir(ROOT)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*',instance):raise ValueError('Invalid instance name')
    if not math.isfinite(rate) or rate<=0:raise ValueError('Invalid hourly rate')
    models=json.loads(Path('configs/cloud/models.json').read_text())
    if model not in models:raise ValueError('Invalid model')
    cfg=json.loads(Path('configs/cloud/a100-study.json').read_text())
    LEDGER.parent.mkdir(parents=True,exist_ok=True)
    with Path('outputs/cloud-results/.launch.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another Brev launch is already running') from None
        try:
            remaining=25.0-previous_cost(LEDGER)
        except Exception:
            run('brev','stop',instance,timeout=300)
            raise
        if remaining<.5:
            run('brev','stop',instance,timeout=300)
            raise RuntimeError('Local cloud budget allowance exhausted; inspect actual Brev billing')
        hours=min(.5 if pilot else cfg['max_runtime_hours'],remaining/rate*.85)
        if hours<.1:
            run('brev','stop',instance,timeout=300)
            raise RuntimeError('Insufficient remaining cloud compute allowance')
        print(f'계획: 최대 {hours:.2f}시간, 시간당 ${rate:.3f}, 기존 추정 ${25-remaining:.3f}. 실제 과금은 Brev에서 확인하세요.',flush=True)
        started=time.time();status='unconfirmed';backup=None;failure=None;remote_started=False
        try:
            run(sys.executable,'-m','scripts.cloud.prepare','outputs/cloud-transfer/nge-bundle-v1')
            run('brev','refresh',timeout=180)
            prepare_remote(instance)
            run('brev','copy','outputs/cloud-transfer/nge-bundle-v1',f'{instance}:/home/ubuntu/workspace/nge-evo/',timeout=1200)
            remote_started=True
            command=f'cd {REMOTE} && bash scripts/cloud/bootstrap.sh {rate} {hours:.6f}' + (' --pilot' if pilot else '') + f' --model {model}' + (' --matched' if matched else '')
            remote(instance,command,timeout=hours*3600+600)
        except BaseException as exc:
            failure=exc
            print(f'GPU 작업 중단: {type(exc).__name__}: {exc}',file=sys.stderr,flush=True)
        finally:
            # The user explicitly requested stopping after the work. Never delete the workspace.
            if remote_started:
                try:
                    output=(f'cloud-matched{"-pilot" if pilot else ""}-{model}-v1' if matched else
                            ('cloud-pilot' if pilot else 'cloud-study') + ('' if model=='qwen35-4b' else f'-{model}') + '-v1')
                    command=f'cd {REMOTE} && python3 -m scripts.cloud.backup create outputs/{output}'
                    remote(instance,command,timeout=1800)
                    stamp=time.strftime('%Y%m%d-%H%M%S');dest=Path('outputs/cloud-results')/f'run-{stamp}-{os.getpid()}'
                    dest.mkdir(mode=0o700)
                    run('brev','copy',f'{instance}:{REMOTE}/outputs/{output}',dest,timeout=3600)
                    backup=dest/output
                    run(sys.executable,'-m','scripts.cloud.backup','verify',backup,timeout=1800)
                    print(f'검증된 로컬 백업: {backup}',flush=True)
                except Exception as exc:
                    print(f'로컬 백업 실패; 원격 workspace는 보존됩니다: {exc}',file=sys.stderr,flush=True)
                    if failure is None:failure=exc
            try:
                run('brev','stop',instance,timeout=300)
                wait_stopped(instance)
                status='stopped'
                print('Brev STOPPED 상태 확인. 콘솔에서 스토리지 요금을 확인하세요.',flush=True)
            except Exception as exc:
                print(f'인스턴스 중지 실패: {exc}. Brev 콘솔에서 즉시 확인하세요.',file=sys.stderr,flush=True)
                if failure is None:failure=exc
            ended=time.time();record={'instance':instance,'hourly_usd':rate,'start_unix':started,'end_unix':ended,
                'estimated_usd':rate*(ended-started)/3600,'state':status,'pilot':pilot,'model':model,'matched':matched,'backup':str(backup) if backup else None}
            with LEDGER.open('a') as f:f.write(json.dumps(record)+'\n')
            LEDGER.chmod(0o600)
        if failure is not None:raise failure
        if backup is None:raise RuntimeError('No verified local result backup was produced')
        if not pilot:print(f'후처리: .venv/bin/python -m scripts.cloud.finish {backup}',flush=True)
        return backup


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('instance');p.add_argument('hourly_usd',type=float);p.add_argument('--pilot',action='store_true');p.add_argument('--model',default='qwen35-4b');p.add_argument('--matched',action='store_true');a=p.parse_args()
    launch(a.instance,a.hourly_usd,a.pilot,a.model,a.matched)
