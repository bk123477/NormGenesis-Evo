"""AI-label world test probes and analyze paired independent-world changes."""
import fcntl
import json
import os
from pathlib import Path
from scripts.cloud import backup
from scripts.review_upgrade import world_behavior,world_behavior_stats,world_data_suite,world_train_suite

ROOT=Path(__file__).resolve().parents[2]
CONFIGS=[Path('configs/openrouter/paid-pilot-1.json'),Path('configs/openrouter/paid-pilot-2.json')]
MODELS=('qwen35-4b','olmo3-7b');SEEDS=(41,42,43);CONDITIONS=('full','memory_only','static','shuffled_history','no_interaction')


def main():
    os.chdir(ROOT);allowed={'NGE_API_KEY','NGE_BASE_URL','NGE_JUDGE_API_KEY','NGE_JUDGE_BASE_URL'}
    if Path('.env').exists():
        for line in Path('.env').read_text().splitlines():
            key,sep,value=line.partition('=')
            if sep and key in allowed:os.environ[key]=value
    with Path('outputs/cloud-results/.suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        world_data_suite.prepare(world_train_suite.DATA)
        jobs=[]
        for model in MODELS:
            for country in ('kr','us','cn'):
                config=json.loads(Path(f'configs/review_upgrade/world-{country}-test.json').read_text())
                for seed in SEEDS:
                    for condition in CONDITIONS:
                        tag=f'{model}-{config["family_id"]}-{condition}-{seed}'
                        jobs.append((model,country,seed,condition,Path('outputs/world-results')/tag,Path('outputs/world-behavior')/tag))
        for i,(model,country,seed,condition,world,dest) in enumerate(jobs,1):
            print(f'[사회 행동 AI 판정 {i}/{len(jobs)}] {model} {country} seed={seed} {condition}',flush=True)
            if (dest/'backup-manifest.json').exists():backup.verify(dest)
            world_behavior.run(world,CONFIGS,dest);backup.create(dest);backup.verify(dest)
        judges=[json.loads(p.read_text())['model'] for p in CONFIGS]
        for model in MODELS:
            paired={c:[] for c in CONDITIONS}
            for m,country,seed,condition,world,dest in jobs:
                if m==model:paired[condition].append(dest)
            for condition in CONDITIONS[1:]:
                for index,judge in enumerate(judges,1):
                    for scope in ('same','shift'):
                        report=world_behavior_stats.analyze(paired['full'],paired[condition],judge,scope)
                        path=Path('outputs/world-behavior')/f'{model}-vs-{condition}-judge{index}-{scope}-comparison.json'
                        if path.exists():
                            if json.loads(path.read_text())!=report:raise ValueError('Existing behavior report differs')
                        else:path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('AI 행동 진단 완료. 실제 사람 평가 또는 규범의 인과적 증거가 아닙니다.',flush=True)

if __name__=='__main__':main()
