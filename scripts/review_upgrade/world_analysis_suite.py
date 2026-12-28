"""Compute exploratory paired world and contact diagnostics after dataset backup."""
import argparse
import json
from pathlib import Path
import uuid
from scripts.cloud import backup,run
from scripts.review_upgrade import world_analysis,world_exposure,world_data_suite,world_train_suite

MODELS=('qwen35-4b','olmo3-7b');SEEDS=(41,42,43)
CONTROLS=('memory_only','static','shuffled_history','no_interaction')


def prepare(output):
    world_data_suite.prepare(world_train_suite.DATA)
    out=Path(output);source=[]
    for model in MODELS:
        for country in ('kr','us','cn'):
            cfg=json.loads(Path(f'configs/review_upgrade/world-{country}-test.json').read_text())
            for condition in ('full',*CONTROLS):
                for seed in SEEDS:
                    root=Path('outputs/world-results')/f'{model}-{cfg["family_id"]}-{condition}-{seed}'
                    backup.verify(root);source.append({'model':model,'country':country,'condition':condition,'seed':seed,'path':str(root.resolve()),'manifest_sha256':run.sha(root/'backup-manifest.json')})
    inputs={'sources':source,'analysis_code_sha256':run.sha(world_analysis.__file__),'exposure_code_sha256':run.sha(world_exposure.__file__)}
    if out.exists():
        backup.verify(out)
        if json.loads((out/'inputs.json').read_text())!=inputs:raise ValueError('World analysis inputs changed; select a new output')
        print(f'검증된 사회 분석 재사용: {out}');return
    temp=out.with_name(out.name+'.incomplete.'+uuid.uuid4().hex);temp.mkdir(parents=True,mode=0o700)
    (temp/'inputs.json').write_text(json.dumps(inputs,indent=2)+'\n')
    for model in MODELS:
        for country in ('kr','us','cn'):
            selected=[r for r in source if r['model']==model and r['country']==country]
            left=[r['path'] for r in selected if r['condition']=='full']
            for control in CONTROLS:
                right=[r['path'] for r in selected if r['condition']==control]
                for scope in ('same','shift'):
                    for metric in ('acceptance','expected_others'):
                        report=world_analysis.analyze(left,right,scope,metric)
                        (temp/f'{model}-{country}-vs-{control}-{scope}-{metric}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
            for item in selected:
                if item['condition']=='full':
                    report=world_exposure.analyze(item['path'])
                    (temp/f'{model}-{country}-{item["seed"]}-exposure.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (temp/'summary.json').write_text(json.dumps({'origin':'AI-simulated worlds','world_backups':len(source),
        'warning':'Exploratory self-reported state and direct-contact diagnostics; not behavioral compliance, human norms, or proof of causal diffusion.'},indent=2)+'\n')
    backup.create(temp);backup.verify(temp);temp.rename(out);print(json.dumps({'output':str(out),'worlds':len(source)}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();prepare(a.output)
