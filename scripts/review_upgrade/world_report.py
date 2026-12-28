"""Freeze an evidence index after all automated study stages complete."""
import json
from pathlib import Path
import uuid
from scripts.cloud import backup,run
from scripts.review_upgrade import world_eval_suite,world_judge_suite,world_behavior_suite


def prepare(output):
    output=Path(output)
    roots=[Path('outputs/review-upgrade/world-dataset-v1'),Path('outputs/review-upgrade/world-analysis-v1'),
           Path('outputs/review-upgrade/retrieval-audit-v1')]
    judge_roots=[]
    for model in world_eval_suite.MODELS:
        for seed in world_eval_suite.SEEDS:
            roots.append(Path('outputs/world-eval-results')/f'{model}-{seed}')
            for name,_,_ in world_judge_suite.comparisons(seed):
                judge_roots.append(Path('outputs/world-ai-judgments')/f'{model}-{seed}-{name}')
    roots.extend(judge_roots)
    behavior_roots=[];comparisons=[]
    for model in world_behavior_suite.MODELS:
        for country in ('kr','us','cn'):
            cfg=json.loads(Path(f'configs/review_upgrade/world-{country}-test.json').read_text())
            for seed in world_behavior_suite.SEEDS:
                for condition in world_behavior_suite.CONDITIONS:
                    behavior_roots.append(Path('outputs/world-behavior')/f'{model}-{cfg["family_id"]}-{condition}-{seed}')
        for condition in world_behavior_suite.CONDITIONS[1:]:
            for judge in (1,2):
                for scope in ('same','shift'):
                    comparisons.append(Path('outputs/world-behavior')/f'{model}-vs-{condition}-judge{judge}-{scope}-comparison.json')
    roots.extend(behavior_roots)
    for root in roots:backup.verify(root)
    inputs={'backups':{str(p):run.sha(p/'backup-manifest.json') for p in roots},
            'behavior_comparisons':{str(p):run.sha(p) for p in comparisons},'code_sha256':run.sha(__file__)}
    if output.exists():
        backup.verify(output)
        if json.loads((output/'inputs.json').read_text())!=inputs:raise ValueError('Report inputs changed; preserve report and select new output')
        print(f'검증된 종합 보고서 재사용: {output}');return
    report={'status':'automated exploratory results only',
            'retrieval':json.loads((roots[2]/'report.json').read_text()),
            'transfer_judge':{str(p):{'scores':json.loads((p/'scores/summary.json').read_text()),
                'factorial_judge_1':json.loads((p/'factorial-judge-1.json').read_text()),
                'factorial_judge_2':json.loads((p/'factorial-judge-2.json').read_text())} for p in judge_roots},
            'behavior_contrasts':{str(p):json.loads(p.read_text()) for p in comparisons},
            'world_analysis_directory':str(roots[1]),
            'limitations':['AI authored and AI judged; no human evaluation or population representation.',
                'Translated topics are correlated; small numbers of independent worlds and topics; no multiple-comparison correction.',
                'Self-reported and AI-labeled simulated changes do not establish real social norms or causal diffusion.']}
    temp=output.with_name(output.name+'.incomplete.'+uuid.uuid4().hex);temp.mkdir(parents=True,mode=0o700)
    (temp/'inputs.json').write_text(json.dumps(inputs,indent=2)+'\n')
    (temp/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    backup.create(temp);backup.verify(temp);temp.rename(output)
    print(f'종합 보고서 검증 완료: {output}',flush=True)


if __name__=='__main__':prepare(Path('outputs/review-upgrade/world-final-report-v1'))
