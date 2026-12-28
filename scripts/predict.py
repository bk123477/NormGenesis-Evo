"""Generate frozen-checkpoint responses for public human-written test contexts."""
import argparse
import hashlib
import json
from pathlib import Path
import uuid


def validate_test_rows(rows, allow_mock=False):
    if not rows or any(r.get('split') != 'test' or (r.get('synthetic_fixture', True) and not allow_mock) for r in rows):
        raise ValueError('Independent, non-fixture test contexts required')
    if len({r['item_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate item IDs')


def checkpoint(model_path, test_path, output_path, rows, max_new_tokens):
    model_path, test_path, output_path = Path(model_path).resolve(), Path(test_path), Path(output_path)
    weights = sorted(model_path.glob('*.safetensors'))
    files = weights + [model_path/'config.json', model_path/'tokenizer.json', model_path/'tokenizer_config.json']
    if not weights or not all(p.exists() for p in files):
        raise ValueError('Local model config, weights and tokenizer required')
    files += [model_path/name for name in ('generation_config.json', 'special_tokens_map.json',
              'added_tokens.json', 'vocab.json', 'merges.txt', 'chat_template.jinja') if (model_path/name).exists()]
    hashes = {}
    for path in files:
        h=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
        hashes[path.name]=h.hexdigest()
    manifest={'model':str(model_path),'model_sha256':hashes,'input_sha256':hashlib.sha256(test_path.read_bytes()).hexdigest(),
              'max_new_tokens':max_new_tokens,'decoding':'greedy'}
    meta=Path(str(output_path)+'.manifest.json')
    if meta.exists():
        if json.loads(meta.read_text())!=manifest:raise ValueError('Prediction inputs changed; use a new output')
    elif output_path.exists():
        raise ValueError('Existing predictions have no provenance manifest')
    else:
        meta.write_text(json.dumps(manifest,indent=2)+'\n')
    done=[]
    if output_path.exists():
        content=output_path.read_bytes();lines=[x for x in content.splitlines() if x.strip()]
        complete=[];truncated=False
        for index,line in enumerate(lines):
            try:row=json.loads(line)
            except (json.JSONDecodeError,UnicodeDecodeError):
                if index!=len(lines)-1:raise ValueError('Corrupt prediction checkpoint before final line') from None
                truncated=True;break
            done.append(row['item_id']);complete.append(line)
        if truncated or (content and not content.endswith(b'\n')):
            preserved=output_path.with_name(output_path.name+'.incomplete.'+uuid.uuid4().hex)
            output_path.rename(preserved)
            output_path.write_bytes(b''.join(line+b'\n' for line in complete))
            print(f'Incomplete prediction checkpoint preserved: {preserved}',flush=True)
    if len(done)!=len(set(done)) or not set(done)<={r['item_id'] for r in rows}:
        raise ValueError('Invalid prediction checkpoint IDs')
    return set(done)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('test_jsonl')
    p.add_argument('output')
    p.add_argument('--max-new-tokens', type=int, default=256)
    p.add_argument('--allow-mock', action='store_true', help='Engineering-only fixtures; never use for research results')
    a = p.parse_args()
    rows = [json.loads(s) for s in Path(a.test_jsonl).read_text().splitlines() if s.strip()]
    validate_test_rows(rows, a.allow_mock)
    for r in rows:
        if any(m['role'] not in {'system', 'user'} for m in r['messages']):
            raise ValueError('Test context may contain only public system/user messages, no gold answer')
    done=checkpoint(a.model,a.test_jsonl,a.output,rows,a.max_new_tokens)
    if len(done)==len(rows):return
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model)
    model.eval()
    device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    model.to(device)
    with Path(a.output).open('a') as f, torch.inference_mode():
        for r in rows:
            if r['item_id'] in done:continue
            inputs = tokenizer.apply_chat_template(r['messages'], add_generation_prompt=True, return_tensors='pt').to(device)
            output = model.generate(inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
                                    max_new_tokens=a.max_new_tokens, pad_token_id=tokenizer.eos_token_id)
            f.write(json.dumps({'item_id':r['item_id'], 'country':r['country'], 'cluster_id':r['cluster_id'],
                'model':a.model, 'synthetic_fixture':r.get('synthetic_fixture',True), 'response':tokenizer.decode(output[0,inputs.shape[1]:],skip_special_tokens=True)},ensure_ascii=False)+'\n')
            f.flush()


if __name__ == '__main__':
    main()
