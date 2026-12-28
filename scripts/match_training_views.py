"""Select identical targets under a shared token budget for history ablations."""
import argparse
import json
from pathlib import Path
import random


def pair(full, no_history, tokenizer, budget, max_length, seed):
    left={r['id']:r for r in full};right={r['id']:r for r in no_history}
    if not left or len(left)!=len(full) or len(right)!=len(no_history) or left.keys()!=right.keys():
        raise ValueError('Both views require identical, unique target IDs')
    ids=sorted(left);random.Random(seed).shuffle(ids)
    out1=[];out2=[];used1=used2=0
    for key in ids:
        a,b=left[key],right[key]
        if a['messages'][-1] != b['messages'][-1] or a['split']!='train' or b['split']!='train':
            raise ValueError('Targets and train splits must match')
        lengths=[len(tokenizer.apply_chat_template(r['messages'],tokenize=True,add_generation_prompt=False)) for r in (a,b)]
        if max(lengths)>max_length or used1+lengths[0]>budget or used2+lengths[1]>budget:continue
        out1.append(a);out2.append(b);used1+=lengths[0];used2+=lengths[1]
    if not out1:raise ValueError('No matched target fits both budgets')
    return out1,out2,{'examples':len(out1),'full_input_tokens':used1,'no_history_input_tokens':used2,
                       'budget_per_view':budget,'max_length':max_length,'seed':seed,'candidate_examples':len(ids)}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('full','no_history','model','output'):p.add_argument(name)
    p.add_argument('--budget',type=int,required=True);p.add_argument('--max-length',type=int,default=512);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    from transformers import AutoTokenizer
    read=lambda p:[json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
    left,right,report=pair(read(a.full),read(a.no_history),AutoTokenizer.from_pretrained(a.model),a.budget,a.max_length,a.seed)
    dest=Path(a.output);dest.mkdir(parents=True,exist_ok=False)
    for name,rows in [('full.jsonl',left),('no_history.jsonl',right)]:
        (dest/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    (dest/'selection.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
