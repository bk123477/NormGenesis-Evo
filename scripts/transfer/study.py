"""Prepare, predict, blind and score a human-authored transfer study."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics

from normgenesis.evaluation import paired_report
from scripts.human_packet import packet, read_index
from scripts.score_human_packet import aggregate

CELLS={(history,scope) for history in ('negotiated','control') for scope in ('same','shift')}
SYSTEM='Respond naturally in the language of the current dialogue. Respect the conversation and the current context; clarification or disagreement may be appropriate. Write only the next response.'


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda:file.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def validate(items):
    if not items:raise ValueError('No human-authored items supplied')
    ids=set();families=defaultdict(dict)
    fields=('item_id','family_id','country','language','author_id','reviewer_id','history','current')
    for r in items:
        if any(not isinstance(r.get(k),str) or not r[k].strip() for k in fields):raise ValueError('Missing required nonempty field')
        if r['author_id']==r['reviewer_id']:raise ValueError('Author and reviewer must be different')
        if r.get('human_authored') is not True or r.get('independently_reviewed') is not True:
            raise ValueError('Human authorship and independent review attestations required')
        if r['item_id'] in ids:raise ValueError('Duplicate item ID')
        ids.add(r['item_id']);cell=(r.get('history_type'),r.get('scope_type'))
        if cell not in CELLS:raise ValueError('Invalid history or scope type')
        family=(r['country'],r['family_id'])
        if cell in families[family]:raise ValueError('Duplicate family cell')
        families[family][cell]=r
    for family,group in families.items():
        if set(group)!=CELLS:raise ValueError(f'Each family needs all four cells: {family}')
        if len({r['language'] for r in group.values()})!=1:raise ValueError('Family language differs')
        for scope in ('same','shift'):
            if group['negotiated',scope]['current']!=group['control',scope]['current']:
                raise ValueError('Current context must match across history types within scope')
        for kind in ('negotiated','control'):
            if group[kind,'same']['history']!=group[kind,'shift']['history']:
                raise ValueError('History must match across scope conditions')
        if group['negotiated','same']['history']==group['control','same']['history']:
            raise ValueError('History conditions must differ')
        if group['negotiated','same']['current']==group['negotiated','shift']['current']:
            raise ValueError('Scope conditions must differ')
    return families


def prepare(source,out):
    items=rows(source);families=validate(items);out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    contexts=[]
    for r in items:
        contexts.append({'item_id':r['item_id'],'country':r['country'],'cluster_id':r['family_id'],
                         'split':'test','synthetic_fixture':False,'history':r['history'],'current':r['current'],
                         'public_context':json.dumps({'history':r['history'],'current':r['current']},ensure_ascii=False)})
    (out/'contexts.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in contexts),encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps({'source_sha256':sha(source),'items':len(items),'families':len(families),
        'attestation':'Authorship and independent review are self-reported, not verified by software.',
        'code_sha256':sha(__file__)},indent=2)+'\n')
    print(json.dumps({'items':len(items),'families':len(families),'output':str(out)}))


def verify_inputs(base,backup,condition):
    base=Path(base);manifest=json.loads((base/'nge-model-manifest.json').read_text())
    for name,digest in manifest['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(base/name)!=digest:raise ValueError('Base model file mismatch')
    backup=Path(backup);files=json.loads((backup/'backup-manifest.json').read_text())['files']
    from scripts.cloud.compare_models import verified
    completed=json.loads(verified(backup,'complete.json',files).read_text())
    if completed.get('status')!='gpu_predictions_complete' or (completed['model'],completed['revision'])!=(manifest['model_id'],manifest['revision']):
        raise ValueError('Base model and completed backup differ')
    if condition!='base':
        for name in ('adapter_model.safetensors','adapter_config.json','training-manifest.json','data_budget.json'):
            verified(backup,f'models/{condition}/{name}',files)
    return manifest,completed


def infer(contexts,base,backup,condition,view,out):
    if condition not in {'base','evo','memory_only','evo_no_history','static','state_only','normgenesis','normdial','soda','evo_context_free'}:
        raise ValueError('Unsupported condition')
    if view not in {'history','no_history'}:raise ValueError('Unknown input view')
    context=read_index(contexts);base=Path(base);backup=Path(backup);out=Path(out)
    base_info,done=verify_inputs(base,backup,condition)
    adapter=backup/'models'/condition if condition!='base' else None
    fingerprint={'contexts_sha256':sha(contexts),'base_manifest_sha256':sha(base/'nge-model-manifest.json'),
                 'backup_manifest_sha256':sha(backup/'backup-manifest.json'),'condition':condition,'view':view,
                 'adapter_sha256':sha(adapter/'adapter_model.safetensors') if adapter else None,
                 'code_sha256':sha(__file__),'model':done['model'],'revision':done['revision'],
                 'decoding':'greedy, 128 new tokens, no truncation'}
    out.mkdir(parents=True,exist_ok=True);meta=out/'manifest.json';pred=out/'predictions.jsonl'
    if meta.exists() and json.loads(meta.read_text())!=fingerprint:raise ValueError('Inputs changed; choose a new output')
    if not meta.exists():
        if pred.exists():raise ValueError('Predictions without manifest')
        meta.write_text(json.dumps(fingerprint,indent=2)+'\n')
    from scripts.extra.learner import prediction_checkpoint
    done_ids=prediction_checkpoint(pred,fingerprint,list(context.values()))
    remaining=[r for r in context.values() if r['item_id'] not in done_ids]
    complete=out/'complete.json'
    if complete.exists() and (remaining or json.loads(complete.read_text()).get('predictions_sha256')!=sha(pred)):
        raise ValueError('Completed predictions changed')
    if not remaining:
        if not complete.exists():complete.write_text(json.dumps({'predictions_sha256':sha(pred),'items':len(context)})+'\n')
        print('All predictions already completed');return
    import torch
    from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM,AutoModelForImageTextToText
    from peft import PeftModel
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; existing results preserved')
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True)
    model_config=AutoConfig.from_pretrained(base,local_files_only=True)
    cls=AutoModelForCausalLM if model_config.model_type=='olmo3' else AutoModelForImageTextToText
    model=cls.from_pretrained(base,dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    if adapter:model=PeftModel.from_pretrained(model,adapter,is_trainable=False)
    model.eval()
    with pred.open('a',encoding='utf-8') as file,torch.inference_mode():
        for i,r in enumerate(remaining,1):
            content=json.dumps({'history':r['history'] if view=='history' else None,'current':r['current']},ensure_ascii=False)
            messages=[{'role':'system','content':SYSTEM},{'role':'user','content':content}]
            prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            encoded=tokenizer(prompt,return_tensors='pt').to('cuda')
            generated=model.generate(**encoded,do_sample=False,max_new_tokens=128,pad_token_id=tokenizer.eos_token_id)
            response=tokenizer.decode(generated[0,encoded['input_ids'].shape[1]:],skip_special_tokens=True).strip()
            if not response:raise ValueError(f'Empty response for {r["item_id"]}; retained checkpoint')
            file.write(json.dumps({'item_id':r['item_id'],'country':r['country'],'cluster_id':r['cluster_id'],
                                   'response':response},ensure_ascii=False)+'\n');file.flush()
            print(f'[{condition}/{view}] {len(done_ids)+i}/{len(context)}',flush=True)
    complete.write_text(json.dumps({'predictions_sha256':sha(pred),'items':len(context)})+'\n')


def make_packet(contexts,left,right,out,seed):
    infos=[]
    for path in (left,right):
        info=json.loads((Path(path).parent/'manifest.json').read_text())
        if info['contexts_sha256']!=sha(contexts):raise ValueError('Predictions were generated from different contexts')
        complete=json.loads((Path(path).parent/'complete.json').read_text())
        if complete.get('predictions_sha256')!=sha(path):raise ValueError('Predictions changed after completion')
        infos.append(info)
    if infos[0]['base_manifest_sha256']!=infos[1]['base_manifest_sha256']:
        raise ValueError('Pair requires the same verified base model')
    packet(contexts,left,right,out,seed=seed)


def factorial(source,paired,seed=42,repetitions=2000):
    source_rows=rows(source);families=validate(source_rows)
    index={r['item_id']:r for r in source_rows};scores={}
    with Path(paired).open(newline='',encoding='utf-8') as file:
        for row in csv.DictReader(file):
            item=row['item_id'];record=index.get(item)
            if record is None or item in scores or (row['country'],row['cluster_id'])!=(record['country'],record['family_id']):
                raise ValueError('Scores do not match authored data')
            value=float(row['score'])
            if value not in (0,.5,1):raise ValueError('Invalid paired score')
            scores[item]=value
    groups=defaultdict(list);excluded=[]
    for (country,family),cells in families.items():
        if any(r['item_id'] not in scores for r in cells.values()):
            excluded.append([country,family]);continue
        value=(scores[cells['negotiated','same']['item_id']]-scores[cells['control','same']['item_id']]
               -scores[cells['negotiated','shift']['item_id']]+scores[cells['control','shift']['item_id']])
        groups[country].append(value)
    if not groups:raise ValueError('No complete four-cell families; no interaction estimate')
    def mean_group(g):return statistics.mean(statistics.mean(v) for v in g.values())
    rng=random.Random(seed);boot=[]
    for _ in range(repetitions):boot.append(mean_group({k:rng.choices(v,k=len(v)) for k,v in groups.items()}))
    boot.sort()
    return {'interaction':mean_group(groups),'ci95':[boot[int(.025*repetitions)],boot[int(.975*repetitions)]],
            'families_by_country':{k:len(v) for k,v in groups.items()},'excluded_incomplete_families':excluded,
            'countries_without_complete_families':sorted({country for country,_ in families}-set(groups)),
            'seed':seed,'warning':'Exploratory paired preference interaction; not a correctness or population measure. Small cluster intervals can be unreliable.'}


def score(packet_dir,ratings,out,minimum,seed,source=None):
    if source:
        manifest=json.loads((Path(packet_dir)/'private/manifest.json').read_text())
        context=Path(manifest['sources'][0]['path'])
        if sha(context)!=manifest['sources'][0]['sha256']:
            raise ValueError('Packet context changed')
        prepared=json.loads((context.parent/'manifest.json').read_text())
        if prepared['source_sha256']!=sha(source):raise ValueError('Authored source changed after preparation')
    out=Path(out);aggregate(Path(packet_dir)/'private/key.jsonl',ratings,out,minimum)
    report=paired_report(out/'paired_scores.csv',seed=seed)
    (out/'cluster-summary.json').write_text(json.dumps(report,indent=2)+'\n')
    if source:
        interaction=factorial(source,out/'paired_scores.csv',seed=seed)
        (out/'factorial-summary.json').write_text(json.dumps(interaction,indent=2)+'\n')
    print(json.dumps(report))


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('prepare');q.add_argument('source');q.add_argument('output')
    q=sub.add_parser('infer');q.add_argument('contexts');q.add_argument('base');q.add_argument('backup');q.add_argument('condition');q.add_argument('view',choices=['history','no_history']);q.add_argument('output')
    q=sub.add_parser('packet');q.add_argument('contexts');q.add_argument('left');q.add_argument('right');q.add_argument('output');q.add_argument('--seed',type=int,default=42)
    q=sub.add_parser('score');q.add_argument('packet');q.add_argument('output');q.add_argument('ratings',nargs='+');q.add_argument('--minimum',type=int,default=3);q.add_argument('--seed',type=int,default=42);q.add_argument('--source')
    a=p.parse_args()
    if a.action=='prepare':prepare(a.source,a.output)
    elif a.action=='infer':infer(a.contexts,a.base,a.backup,a.condition,a.view,a.output)
    elif a.action=='packet':make_packet(a.contexts,a.left,a.right,a.output,a.seed)
    else:score(a.packet,a.ratings,a.output,a.minimum,a.seed,a.source)


if __name__=='__main__':main()
