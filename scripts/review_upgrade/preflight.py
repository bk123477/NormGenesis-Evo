"""Read-only checks before a user starts the paid end-to-end study."""
import json
import os
from pathlib import Path
import shutil
from urllib.parse import urlsplit
from scripts.cloud import full_study,launch
from scripts.review_upgrade import world_eval_suite


def check():
    for executable in ('brev','ssh'):
        if not shutil.which(executable):raise RuntimeError(f'Missing executable: {executable}')
    used=launch.previous_cost(launch.LEDGER)
    from scripts.review_upgrade import backup_milestone
    backup_milestone.initialize()
    bundle=Path('outputs/cloud-transfer/nge-bundle-v1/bundle-manifest.json')
    for model in world_eval_suite.MODELS:
        if full_study.existing_backup(model,False,bundle) is None:raise RuntimeError(f'Verified previous model backup missing: {model}')
    env=dict(os.environ)
    if Path('.env').exists():
        for line in Path('.env').read_text().splitlines():
            key,sep,value=line.partition('=')
            if sep and key in ('NGE_API_KEY','NGE_BASE_URL'):env[key]=value
    if not env.get('NGE_API_KEY') or urlsplit(env.get('NGE_BASE_URL','')).hostname!='openrouter.ai':
        raise RuntimeError('OpenRouter API key or base URL missing; check .env without sharing the key')
    policy=json.loads(Path('configs/openrouter/paid-budget.json').read_text())
    for name in ('paid-pilot-1.json','paid-pilot-2.json'):
        model=json.loads((Path('configs/openrouter')/name).read_text())['model']
        if model not in policy['models']:raise RuntimeError('AI judge missing from shared paid policy')
    print(f'사전 확인 완료: 기존 모델 백업, 로컬 도구, OpenRouter 설정; 기존 Brev 추정 사용액 ${used:.2f}. GPU 자동 비용 상한 없음.',flush=True)
    print('원격 가중치·GPU 실행·실제 가격과 잔액은 확인되지 않았습니다.',flush=True)


if __name__=='__main__':check()
