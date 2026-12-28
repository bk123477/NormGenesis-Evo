"""Run extra models in an isolated workspace, reusing the existing budget ledger."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid

from scripts.cloud import compare_models,full_study,launch,run
from scripts.extra import finish

ROOT=Path(__file__).resolve().parents[2]
ORIGINAL=Path('outputs/cloud-transfer/nge-bundle-v1')
STAGE=Path('outputs/cloud-transfer/nge-extra-v3')
REMOTE='/home/ubuntu/workspace/nge-evo/nge-extra-v3'
EXTRA=('configs/extra/models.json','scripts/extra/__init__.py','scripts/extra/learner.py',
       'scripts/extra/worker.py','scripts/extra/bootstrap.sh')
MODELS=('gemma4-12b','exaone45-33b')


def progress(step, label):
    print(f'\n[전체 단계 {step}/11] {label}', flush=True)


def stop_instance(instance):
    for attempt in range(3):
        try:
            launch.run('brev','stop',instance,timeout=300)
            break
        except (subprocess.SubprocessError, OSError) as exc:
            print(f'중지 요청 실패 ({attempt+1}/3): {exc}',flush=True)
            if attempt<2:time.sleep(3*(attempt+1))
    # A failed API response can still mean the stop request succeeded.
    launch.wait_stopped(instance)


def model_storage_command():
    return '''mkdir -p outputs && \
test "$(findmnt -n -o TARGET -T /data)" = /data && \
if [ ! -d /data/nge-extra-v3-model ]; then \
  sudo -n mkdir /data/nge-extra-v3-model && sudo -n chown "$(id -u):$(id -g)" /data/nge-extra-v3-model; \
fi && test -w /data/nge-extra-v3-model && \
if [ -d ../nge-extra-v1/outputs/extra-model/gemma4-12b ] && [ ! -e /data/nge-extra-v3-model/gemma4-12b ] && [ ! -L /data/nge-extra-v3-model/gemma4-12b ]; then \
  ln -s "$(cd ../nge-extra-v1/outputs/extra-model && pwd -P)/gemma4-12b" /data/nge-extra-v3-model/gemma4-12b; \
fi && \
if [ -L outputs/extra-model ] && [ "$(readlink outputs/extra-model)" = ../../nge-extra-v1/outputs/extra-model ]; then \
  test ! -e outputs/extra-model.v1-preserved-link && test ! -L outputs/extra-model.v1-preserved-link && \
  mv outputs/extra-model outputs/extra-model.v1-preserved-link; \
fi && \
if [ ! -e outputs/extra-model ] && [ ! -L outputs/extra-model ]; then \
  ln -s /data/nge-extra-v3-model outputs/extra-model; \
fi && test "$(readlink -f outputs/extra-model)" = /data/nge-extra-v3-model'''


def remote_command(rate,hours,model,pilot):
    headers = '''include_dir=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))') && \
if [ ! -f "$include_dir/Python.h" ]; then \
  python_version=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")') && \
  sudo -n apt-get update && sudo -n apt-get install -y "python${python_version}-dev"; \
fi && test -f "$include_dir/Python.h"'''
    return f'cd {REMOTE} && {model_storage_command()} && {headers} && bash scripts/extra/bootstrap.sh {rate} {hours:.6f} {model}' + (' --pilot' if pilot else '')


def stage():
    original=json.loads((ORIGINAL/'bundle-manifest.json').read_text())['files']
    for name,digest in original.items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or run.sha(ORIGINAL/path)!=digest:
            raise ValueError('Original bundle changed; preserve it and inspect before proceeding')
    expected=dict(original)
    for name in EXTRA:expected[name]=run.sha(name)
    if STAGE.exists():
        actual=json.loads((STAGE/'bundle-manifest.json').read_text())['files']
        files={str(p.relative_to(STAGE)) for p in STAGE.rglob('*') if p.is_file()}
        extras=files-set(expected)-{'bundle-manifest.json'}
        caches={name for name in extras if Path(name).parent==Path('scripts/extra/__pycache__')
                and Path(name).suffix=='.pyc' and not (STAGE/name).is_symlink()}
        if actual!=expected or extras!=caches or set(expected)-files or any(run.sha(STAGE/n)!=v for n,v in expected.items()):
            raise ValueError('Extra bundle changed; preserve it and use a new version')
        if caches:
            quarantine=STAGE.with_name(STAGE.name+'-cache-'+uuid.uuid4().hex)
            for name in sorted(caches):
                dest=quarantine/name;dest.parent.mkdir(parents=True,exist_ok=True)
                (STAGE/name).rename(dest)
            print(f'번들 외 Python 캐시 보존: {quarantine}',flush=True)
        return
    temporary=STAGE.with_name(STAGE.name+'.incomplete.'+uuid.uuid4().hex)
    temporary.mkdir(parents=True,mode=0o700)
    for name in original:
        dest=temporary/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ORIGINAL/name,dest)
    for name in EXTRA:
        dest=temporary/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,dest)
    (temporary/'bundle-manifest.json').write_text(json.dumps({'files':expected,'excluded':'API keys, NormAd, private human data'},indent=2)+'\n')
    temporary.rename(STAGE)


def existing(model,pilot):
    if not launch.LEDGER.exists():return None
    models=json.loads(Path('configs/extra/models.json').read_text())
    cfg=json.loads(Path('configs/cloud/a100-study.json').read_text());cfg.update(models[model])
    if pilot:cfg['token_budget']=1000
    for line in reversed(launch.LEDGER.read_text().splitlines()):
        row=json.loads(line)
        if row.get('state')!='stopped' or not row.get('extra') or row.get('model')!=model or row.get('pilot')!=pilot or not row.get('backup'):continue
        path=Path(row['backup']);complete=path/'complete.json'
        if not complete.is_file():continue
        manifest=json.loads((path/'backup-manifest.json').read_text())['files']
        for name,digest in manifest.items():
            relative=Path(name)
            if relative.is_absolute() or '..' in relative.parts or not (path/relative).is_file() or run.sha(path/relative)!=digest:
                raise ValueError(f'Extra backup changed: {path/relative}')
        done=json.loads(complete.read_text())
        status='engineering_pilot_complete' if pilot else 'gpu_predictions_complete'
        if done.get('status')!=status or done.get('model')!=cfg['model_id'] or done.get('revision')!=cfg['model_revision'] or json.loads((path/'effective-config.json').read_text())!=cfg:
            raise ValueError('Extra backup has different model or configuration')
        if not pilot and (done.get('source_bundle_sha256')!=run.sha(STAGE/'bundle-manifest.json') or done.get('socialdial_gold_sha256')!=run.sha('outputs/pipeline-v1/socialdial-evalset/gold.jsonl')):
            raise ValueError('Extra backup has different study inputs')
        return path
    return None


def execute(instance,rate,model,pilot):
    old=existing(model,pilot)
    if old is not None:
        print(f'기존 추가 결과 재사용: {old}',flush=True);return old
    remaining=25-launch.previous_cost(launch.LEDGER)
    if remaining<.5:raise RuntimeError('기존 GPU 계획 한도에 도달했습니다. 실제 청구액을 확인하세요.')
    hours=min(.5 if pilot else 4,remaining/rate*.8)
    if hours<.1:raise RuntimeError('남은 GPU 계획 예산이 부족합니다')
    full_study.require_stopped(instance)
    started=time.time();status='unconfirmed';backup=None;failure=None;copied=False
    try:
        launch.run('brev','start',instance,timeout=600)
        launch.run('brev','refresh',timeout=180)
        launch.prepare_remote(instance)
        launch.run('brev','copy',STAGE,f'{instance}:/home/ubuntu/workspace/nge-evo/',timeout=1200)
        copied=True
        command=remote_command(rate,hours,model,pilot)
        launch.remote(instance,command,timeout=hours*3600+600)
    except BaseException as exc:
        failure=exc;print(f'추가 실험 중단: {type(exc).__name__}: {exc}',flush=True)
    finally:
        if copied:
            output=f'extra-{"pilot" if pilot else "study"}-{model}-v1'
            try:
                command=(f'cd {REMOTE} && if [ -d outputs/{output} ] && '
                         f'find outputs/{output} -type f ! -name .run.lock ! -name backup-manifest.json -print -quit | grep -q .; '
                         f'then python3 -m scripts.cloud.backup create outputs/{output}; else exit 3; fi')
                try:
                    launch.remote(instance,command,timeout=1800)
                except subprocess.CalledProcessError as exc:
                    if exc.returncode==3 and failure is not None:
                        print('생성된 실험 파일이 없어 백업을 건너뜁니다.',flush=True)
                    else:raise
                else:
                    dest=Path('outputs/cloud-results-extra')/f'run-{time.strftime("%Y%m%d-%H%M%S")}-{os.getpid()}'
                    dest.mkdir(parents=True,mode=0o700)
                    launch.run('brev','copy',f'{instance}:{REMOTE}/outputs/{output}',dest,timeout=3600)
                    backup=dest/output
                    launch.run(os.sys.executable,'-m','scripts.cloud.backup','verify',backup,timeout=1800)
            except Exception as exc:
                print(f'백업 실패; 원격 작업공간 보존: {exc}',flush=True)
                if failure is None:failure=exc
        try:
            stop_instance(instance);status='stopped'
        except Exception as exc:
            print(f'중지 확인 실패: {exc}. Brev 콘솔에서 즉시 확인하세요.',flush=True)
            if failure is None:failure=exc
        record={'instance':instance,'hourly_usd':rate,'start_unix':started,'end_unix':time.time(),
                'estimated_usd':rate*(time.time()-started)/3600,'state':status,'pilot':pilot,'model':model,
                'matched':False,'extra':True,'backup':str(backup) if backup else None}
        launch.LEDGER.parent.mkdir(parents=True,exist_ok=True)
        with launch.LEDGER.open('a') as file:file.write(json.dumps(record)+'\n')
        launch.LEDGER.chmod(0o600)
    if failure is not None:raise failure
    if backup is None:raise RuntimeError('검증된 백업 없음')
    return backup


def report_results(paths):
    lines=['# 추가 모델 자동 진단 결과','',
           'SocialDial은 중국어 분류 진단이며, 사람 평가와 규범 대표성의 증거가 아니다. 두 추가 모델은 기존 모델과 정밀도와 학습 범위가 다르다.','',
           '| 모델 | SocialDial 베이스 | SocialDial Evo | SocialDial Memory-only | LoSoNA 베이스 | LoSoNA Evo |',
           '|---|---:|---:|---:|---:|---:|']
    for path in paths:
        done=json.loads((path/'complete.json').read_text())
        scores=json.loads((path/'socialdial-summary.json').read_text())['scores']
        summary=path/'summary.json'
        losona=json.loads(summary.read_text()).get('losona_scores',{}) if summary.is_file() else {}
        def value(name):
            result=losona.get(name)
            return f"{result['adapted_accuracy_at_1']:.3f}" if result else '미완료'
        lines.append(f"| {done['model']} | {scores['base']['accuracy']:.3f} | {scores['evo']['accuracy']:.3f} | {scores['memory_only']['accuracy']:.3f} | {value('base-naive')} | {value('evo-naive')} |")
    lines.extend(['','LoSoNA 자동 판정은 각 결과 폴더의 `summary.json`을 확인한다. 사람 평가는 아직 수집하지 않았으며, 이 표만으로 인과 효과나 논문 채택 가능성을 결론낼 수 없다.',''])
    return '\n'.join(lines)


def main(instance,rate):
    os.chdir(ROOT)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*',instance) or not math.isfinite(rate) or rate<=0:raise ValueError('Invalid instance or rate')
    Path('outputs/cloud-results').mkdir(parents=True,exist_ok=True)
    with Path('outputs/cloud-results/.suite.lock').open('a') as suite,Path('outputs/cloud-results/.launch.lock').open('a') as gpu:
        try:fcntl.flock(suite,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('기존 실험이 실행 중입니다. 완료 후 재실행하세요.') from None
        progress(1,'실험 준비 및 기존 번들·예산 확인')
        stage();launch.previous_cost(launch.LEDGER)
        old_bundle=ORIGINAL/'bundle-manifest.json'
        old=[full_study.existing_backup(name,False,old_bundle) for name in full_study.MODELS]
        if any(path is None for path in old):raise ValueError('기존 네 모델 결과가 필요합니다')
        paths=[]
        for i,model in enumerate(MODELS,2):
            progress(i,f'{model} 기술 파일럿 (기존 완료 결과는 재사용)')
            execute(instance,rate,model,True)
        for i,model in enumerate(MODELS,4):
            progress(i,f'{model} 본 실험: 학습·추론·백업 (기존 완료 결과는 재사용)')
            paths.append(execute(instance,rate,model,False))
        progress(6,'기존 모델과 SocialDial 비교')
        report=compare_models.analyze([*old,*paths])
        dest=Path('outputs/cloud-results-extra/combined-socialdial.json');dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if json.loads(dest.read_text())!=report:raise ValueError('기존 추가 비교 결과가 다릅니다; 보존하고 확인하세요')
        else:
            tmp=dest.with_name(dest.name+'.'+uuid.uuid4().hex+'.tmp');tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');tmp.replace(dest)
        for i,(model,path) in enumerate(zip(MODELS,paths),7):
            progress(i,f'{model} 블라인드 인간 평가 자료 준비')
            finish.finish(path,workers=4,human_only=True)
        for i,(model,path) in enumerate(zip(MODELS,paths),9):
            progress(i,f'{model} LoSoNA 자동 판정 및 비교')
            finish.finish(path,workers=4)
        progress(11,'자동 평가 보고서 작성 및 확인')
        report_path=Path('outputs/cloud-results-extra/automatic-report-ko.md')
        content=report_results([*old,*paths])
        if report_path.exists():
            if report_path.read_text()!=content:raise ValueError('기존 보고서가 다릅니다; 보존하고 확인하세요')
        else:
            tmp=report_path.with_name(report_path.name+'.'+uuid.uuid4().hex+'.tmp');tmp.write_text(content);tmp.replace(report_path)
        print('추가 모델 GPU 및 자동 평가 완료. 사람 평가는 별도입니다.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('instance');p.add_argument('hourly_usd',type=float);a=p.parse_args();main(a.instance,a.hourly_usd)
