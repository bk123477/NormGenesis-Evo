"""Build frozen, split-audited training exports from the complete dataset design."""
import argparse
import hashlib
import json
from pathlib import Path
import uuid
from scripts.cloud import backup,full_study,run
from scripts.review_upgrade import world_export,world_split_audit,world_eval_leakage

MODELS=('qwen35-4b','olmo3-7b')
CONDITIONS=('full','memory_only')
SEEDS=(41,42,43)
EVAL_CASES=Path('outputs/review-upgrade/ai-pilot-v3/contexts.jsonl')


def prepare(output):
    output=Path(output)
    if output.exists():
        backup.verify(output)
        info=json.loads((output/'dataset-manifest.json').read_text())
        for path,digest in info['input_files'].items():
            if run.sha(path)!=digest:raise ValueError('Dataset source code or configuration changed; choose a new output')
        for source in info['source_manifests']:
            root=Path(source['path']);backup.verify(root)
            if run.sha(root/'backup-manifest.json')!=source['sha256']:raise ValueError('World backup changed; choose a new output')
        print(f'검증된 데이터 패키지 재사용: {output}');return
    configs=Path('configs/review_upgrade');worlds=[];groups={}
    for model in MODELS:
        prior=full_study.existing_backup(model,False,Path('outputs/cloud-transfer/nge-bundle-v1/bundle-manifest.json'))
        if prior is None:raise ValueError('Verified prior model backup required')
        model_hash=json.loads((prior/'models/evo/training-manifest.json').read_text())['base_manifest_sha256']
        for condition in CONDITIONS:
            group=[]
            for country in ('kr','us','cn'):
                for split in ('train','test'):
                    cfg=json.loads((configs/f'world-{country}-{split}.json').read_text())
                    for seed in SEEDS:
                        path=Path('outputs/world-results')/f'{model}-{cfg["family_id"]}-{condition}-{seed}'
                        backup.verify(path);summary=json.loads((path/'summary.json').read_text())
                        if (summary['condition'],summary['country'],summary['family_id'],summary['split'],summary['world_seed'],summary['model_manifest_sha256']) != (condition,cfg['country'],cfg['family_id'],split,seed,model_hash):
                            raise ValueError(f'World provenance mismatch: {path}')
                        worlds.append(path)
                        if split=='train':group.append(path)
            groups[(model,condition)]=group
    result=world_split_audit.audit(worlds)
    if not result['pass_exact']:raise ValueError('Cross-split exact overlap; inspect before training')
    temp=output.with_name(output.name+'.incomplete.'+uuid.uuid4().hex);temp.mkdir(parents=True,mode=0o700)
    audit_path=temp/'split-audit.json';audit_path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    datasets={}
    for (model,condition),paths in groups.items():
        name=f'{model}-{condition}';world_export.export(paths,temp/name,audit_path);datasets[name]=name
    origin=json.loads((EVAL_CASES.parent/'manifest.json').read_text())
    if not origin.get('origin','').startswith('AI') or origin.get('human_reviewed') is not False:
        raise ValueError('Explicit AI-authored test set required')
    leakage=world_eval_leakage.audit([temp/name/'history.jsonl' for name in datasets],EVAL_CASES)
    (temp/'ai-evaluation-overlap.json').write_text(json.dumps(leakage,ensure_ascii=False,indent=2)+'\n')
    if not leakage['pass_exact']:raise ValueError(f'AI evaluation exact overlap detected; inspect preserved {temp}')
    input_files=[Path(__file__),Path(world_split_audit.__file__),Path(world_export.__file__),Path(world_eval_leakage.__file__),EVAL_CASES,EVAL_CASES.parent/'manifest.json']
    input_files.extend(configs/f'world-{country}-{split}.json' for country in ('kr','us','cn') for split in ('train','test'))
    info={'models':list(MODELS),'conditions':list(CONDITIONS),'worlds':len(worlds),'datasets':datasets,
          'input_files':{str(p):run.sha(p) for p in input_files},
          'source_manifests':[{'path':str(p.resolve()),'sha256':run.sha(p/'backup-manifest.json')} for p in worlds],
          'warning':'AI-simulated data; lexical checks cannot verify semantic or cross-language disjointness.'}
    (temp/'dataset-manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    backup.create(temp);backup.verify(temp);temp.rename(output)
    print(json.dumps({'output':str(output),'worlds':len(worlds),'datasets':len(datasets)}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();prepare(a.output)
