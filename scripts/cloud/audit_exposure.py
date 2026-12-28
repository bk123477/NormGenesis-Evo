"""Audit planned training exposure using the exact learner selection procedure."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import random
import tempfile

from scripts.cloud.learner import TokenizerView, read
from scripts.match_training_views import pair
from scripts.prepare_context_free import prepare
from scripts.train_sft import select_examples


def selected_rows(tokenizer, rows, budget, max_length, seed):
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    selected, used = [], 0
    for row in shuffled:
        messages = row['messages']
        prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        if full[:len(prefix)] != prefix:
            raise ValueError('Training template prefix mismatch')
        if len(full)>max_length or len(full)<=len(prefix) or used+len(full)>budget:
            continue
        selected.append(row)
        used += len(full)
    audit = {}
    _, actual = select_examples(tokenizer, rows, budget, max_length, seed, audit)
    ids = sorted(r['id'] for r in selected)
    digest = hashlib.sha256(json.dumps(ids, ensure_ascii=False).encode()).hexdigest()
    if actual != used or audit['selected_ids_sha256'] != digest:
        raise ValueError('Audit and actual training selection differ')
    return selected, used, audit


def audit_model(tokenizer, cfg, sources):
    budget,max_length,seed = cfg['token_budget'],cfg['max_length'],cfg['seed']
    full,no_history,matched = pair(read(sources['evo']),read(sources['evo_no_history']),
                                   tokenizer,budget,max_length,seed)
    with tempfile.TemporaryDirectory() as tmp:
        context_free = Path(tmp)/'context_free.jsonl'
        prepare(sources['evo'],context_free)
        rows = {name:read(path) for name,path in sources.items() if name!='evo_no_history'}
        rows.update(evo=full,evo_no_history=no_history,evo_context_free=read(context_free))
        selected = {}
        reports = {}
        for name, examples in rows.items():
            chosen,used,details=selected_rows(tokenizer,examples,budget,max_length,seed)
            selected[name]={r['id'] for r in chosen}
            families=Counter(r.get('family') or 'UNSPECIFIED' for r in chosen)
            reports[name]={'selected_examples':len(chosen),'input_tokens':used,
                           'selected_families':len(families) if 'UNSPECIFIED' not in families else None,
                           'examples_by_family':dict(sorted(families.items())) if 'UNSPECIFIED' not in families else None,
                           'selection_audit':details}
        pairs={}
        for left,right in itertools.combinations(('evo','evo_no_history','memory_only','state_only','static'),2):
            pairs[f'{left} vs {right}']={'common_example_ids':len(selected[left]&selected[right]),
                                       'union_example_ids':len(selected[left]|selected[right])}
        return {'matched_history_views':matched,'conditions':reports,'id_overlap':pairs}


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tokenizer_directory')
    parser.add_argument('model', help='Name from configs/cloud/models.json')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    cfg=json.loads(Path('configs/cloud/a100-study.json').read_text())
    models=json.loads(Path('configs/cloud/models.json').read_text())
    if args.model not in models:parser.error('Unknown model')
    cfg.update(models[args.model])
    tokenizer_path=Path(args.tokenizer_directory)
    meta=tokenizer_path/'.cache/huggingface/download/tokenizer.json.metadata'
    if not meta.is_file() or meta.read_text().splitlines()[0]!=cfg['model_revision']:
        raise ValueError('Tokenizer download revision does not match the study model')
    from transformers import AutoTokenizer
    tokenizer=TokenizerView(AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True))
    data=Path('outputs/pipeline-v1/data')
    sources={'evo':data/'evo.full.jsonl','evo_no_history':data/'evo.no_history.jsonl',
             'memory_only':data/'no_update.full.jsonl','state_only':data/'no_memory.full.jsonl',
             'static':data/'static.full.jsonl',
             'normgenesis':Path('outputs/baselines/normgenesis-balanced-v2/baseline.jsonl'),
             'normdial':Path('outputs/benchmarks/normdial-balanced-v1/baseline.jsonl'),
             'soda':Path('outputs/benchmarks/soda-balanced-v1/baseline.jsonl')}
    report={'model':cfg['model_id'],'revision':cfg['model_revision'],'config':cfg,
            'source_sha256':{name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in sources.items()},
            'selection':audit_model(tokenizer,cfg,sources),
            'warning':'Preflight exposure audit only, no training or performance results. Matched IDs do not imply identical generated text.'}
    with Path(args.output).open('x') as out:
        json.dump(report,out,indent=2,ensure_ascii=False);out.write('\n')
    print(json.dumps({'model':args.model,'output':args.output}))
