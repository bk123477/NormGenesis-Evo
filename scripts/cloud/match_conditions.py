"""Match generated encounter/turn IDs across all framework conditions."""
import hashlib
import json
import random


NAMES=('evo','evo_no_history','memory_only','state_only','static')


def match(datasets,tokenizer,budget,max_length,seed):
    if set(datasets)!=set(NAMES) or budget<1 or max_length<2:
        raise ValueError('All five conditions and valid token limits are required')
    indexed={}
    for name,rows in datasets.items():
        indexed[name]={r['id']:r for r in rows}
        if len(indexed[name])!=len(rows) or not rows:
            raise ValueError('Condition IDs must be unique and nonempty')
    common=set.intersection(*(set(r) for r in indexed.values()))
    ids=sorted(common);random.Random(seed).shuffle(ids)
    selected={name:[] for name in NAMES};used={name:0 for name in NAMES}
    excluded={'mismatched_context':0,'invalid_length':0,'budget':0}
    for key in ids:
        rows={name:indexed[name][key] for name in NAMES}
        if any(r.get('split')!='train' or r.get('synthetic_fixture',True) for r in rows.values()):
            raise ValueError('Only non-fixture training rows are permitted')
        if len({(r.get('country'),r.get('family'),r.get('generator_index')) for r in rows.values()})!=1:
            raise ValueError('Matching ID has inconsistent scenario metadata')
        payloads={name:json.loads(row['messages'][1]['content']) for name,row in rows.items()}
        if any(len({p.get(k) for p in payloads.values()})!=1 for k in ('context','relationship','speaker')):
            excluded['mismatched_context']+=1;continue
        if rows['evo']['messages'][-1]!=rows['evo_no_history']['messages'][-1]:
            raise ValueError('History views must have the same target')
        lengths={}
        for name,row in rows.items():
            prefix=tokenizer.apply_chat_template(row['messages'][:-1],tokenize=True,add_generation_prompt=True)
            full=tokenizer.apply_chat_template(row['messages'],tokenize=True,add_generation_prompt=False)
            if full[:len(prefix)]!=prefix:raise ValueError('Chat template prefix mismatch')
            lengths[name]=len(full) if len(full)>len(prefix) else max_length+1
        if any(n>max_length for n in lengths.values()):excluded['invalid_length']+=1;continue
        if any(used[name]+lengths[name]>budget for name in NAMES):excluded['budget']+=1;continue
        for name in NAMES:
            selected[name].append(rows[name]);used[name]+=lengths[name]
    if not selected['evo']:raise ValueError('No common examples fit all conditions')
    ids=sorted(r['id'] for r in selected['evo'])
    report={'shared_candidates':len(common),'selected_examples_per_condition':len(ids),
            'selected_ids_sha256':hashlib.sha256(json.dumps(ids,ensure_ascii=False).encode()).hexdigest(),
            'input_tokens_by_condition':used,'excluded':excluded,'seed':seed,'token_budget':budget,
            'max_length':max_length,
            'warning':'IDs, scenario, relationship, and speaker match; generated histories and targets may differ. Not an estimate of a controlled causal effect.'}
    return selected,report
