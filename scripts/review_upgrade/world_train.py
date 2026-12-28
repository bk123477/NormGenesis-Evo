"""Matched world-history selection and repeated-seed LoRA training."""
import argparse
import hashlib
import json
from pathlib import Path
from scripts.cloud.run import sha
from scripts.train_sft import validate_training_rows


def read(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def select(export,base,output,budget,max_length,seed):
    export=Path(export);base=Path(base);manifest=json.loads((export/'manifest.json').read_text())
    for name in ('history.jsonl','no_history.jsonl'):
        if sha(export/name)!=manifest['outputs_sha256'][name]:raise ValueError('Export data changed')
    full,without=read(export/'history.jsonl'),read(export/'no_history.jsonl')
    validate_training_rows(full);validate_training_rows(without)
    from transformers import AutoTokenizer
    from scripts.cloud.learner import TokenizerView
    from scripts.match_training_views import pair
    tokenizer=TokenizerView(AutoTokenizer.from_pretrained(base,local_files_only=True))
    a,b,report=pair(full,without,tokenizer,budget,max_length,seed)
    ids=sorted(r['id'] for r in a)
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    for name,rows in [('history.jsonl',a),('no_history.jsonl',b)]:
        (out/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    frozen={'source_export_sha256':sha(export/'manifest.json'),'base_manifest_sha256':sha(base/'nge-model-manifest.json'),
            'data_sha256':{n:sha(out/n) for n in ('history.jsonl','no_history.jsonl')},
            'selected_ids_sha256':hashlib.sha256(json.dumps(ids,ensure_ascii=False).encode()).hexdigest(),
            'selection':report,'warning':'Same targets and example IDs; input and supervised exposure may differ.'}
    (out/'manifest.json').write_text(json.dumps(frozen,indent=2)+'\n');print(json.dumps(report))


def train(selection,base,view,seed,output):
    selection=Path(selection);base=Path(base)
    if view not in ('history','no_history'):raise ValueError('Unknown view')
    manifest=json.loads((selection/'manifest.json').read_text())
    for name,digest in manifest['data_sha256'].items():
        if sha(selection/name)!=digest:raise ValueError('Matched data changed')
    if sha(base/'nge-model-manifest.json')!=manifest['base_manifest_sha256']:raise ValueError('Base manifest changed')
    for name,digest in json.loads((base/'nge-model-manifest.json').read_text())['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(base/name)!=digest:raise ValueError('Base model file mismatch')
    from scripts.cloud.learner import train as train_lora
    cfg=json.loads(Path('configs/cloud/a100-study.json').read_text());cfg['seed']=seed
    cfg['token_budget']=manifest['selection']['budget_per_view'];cfg['max_length']=manifest['selection']['max_length']
    model_info=json.loads((base/'nge-model-manifest.json').read_text());cfg.update(model_id=model_info['model_id'],model_revision=model_info['revision'])
    train_lora(selection/f'{view}.jsonl',base,output,cfg)
    report=json.loads((Path(output)/'data_budget.json').read_text())
    if report['selection_audit']['selected_ids_sha256']!=manifest['selected_ids_sha256']:
        raise ValueError('Training selected different example IDs; preserve run, do not compare')
    print(json.dumps({'output':str(output),'seed':seed,'view':view,'examples':report['examples']}))

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('select');q.add_argument('--export',required=True);q.add_argument('--base',required=True);q.add_argument('--output',required=True);q.add_argument('--budget',type=int,default=100000);q.add_argument('--max-length',type=int,default=512);q.add_argument('--seed',type=int,default=42)
    q=sub.add_parser('train');q.add_argument('--selection',required=True);q.add_argument('--base',required=True);q.add_argument('--view',choices=['history','no_history'],required=True);q.add_argument('--seed',type=int,required=True);q.add_argument('--output',required=True)
    a=p.parse_args()
    if a.action=='select':select(a.export,a.base,a.output,a.budget,a.max_length,a.seed)
    else:train(a.selection,a.base,a.view,a.seed,a.output)
