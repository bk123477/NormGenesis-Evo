"""Full-parameter SFT; optional dependencies and model access are required."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time
import uuid


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def training_manifest(data, model, output, options, versions):
    model=Path(model)
    weights=sorted(model.glob('*.safetensors'))
    files=weights+[model/'config.json',model/'tokenizer.json',model/'tokenizer_config.json']
    if not weights or not all(f.is_file() for f in files):raise ValueError('Base model files missing')
    manifest={'dataset_sha256':file_hash(data),'base_model':str(model),
              'base_sha256':{p.name:file_hash(p) for p in files},'options':options,'versions':versions,
              'training_code_sha256':file_hash(__file__)}
    output=Path(output);output.mkdir(parents=True,exist_ok=True);path=output/'training-manifest.json'
    if path.exists():
        if json.loads(path.read_text())!=manifest:raise ValueError('Training inputs changed; use a new output')
    elif any(output.iterdir()):
        raise ValueError('Existing training output has no manifest; preserve it and use a new output')
    else:path.write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def last_complete_checkpoint(output):
    from transformers.trainer_utils import get_last_checkpoint
    while checkpoint := get_last_checkpoint(str(output)):
        path=Path(checkpoint)
        required=('model.safetensors','config.json','training_args.bin','optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json')
        try:
            state=json.loads((path/'trainer_state.json').read_text())
            valid=type(state.get('global_step')) is int and state['global_step']>0
        except (OSError,ValueError,AttributeError):
            valid=False
        if valid and all((path/f).is_file() for f in required):return checkpoint
        path.rename(path.with_name(path.name+'.incomplete.'+uuid.uuid4().hex))
    return None


def select_examples(tokenizer, raw, token_budget, max_length, seed, audit=None):
    import random
    raw = list(raw)
    random.Random(seed).shuffle(raw)
    rows, used = [], 0
    counts, selected_ids = defaultdict(Counter), []
    for row in raw:
        country = row.get('country', 'UNSPECIFIED')
        counts[country]['candidates'] += 1
        msgs = row["messages"]
        prefix = tokenizer.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
        if full[:len(prefix)] != prefix:
            raise ValueError("Chat template training prefix mismatch; choose a compatible model")
        if len(full) > max_length:
            counts[country]['over_max_length'] += 1
            continue
        if len(full) <= len(prefix):
            counts[country]['empty_target'] += 1
            continue
        if used + len(full) > token_budget:
            counts[country]['over_token_budget'] += 1
            continue
        rows.append({"input_ids": full, "labels": [-100]*len(prefix)+full[len(prefix):]})
        used += len(full)
        counts[country]['selected'] += 1
        counts[country]['input_tokens'] += len(full)
        counts[country]['supervised_tokens'] += len(full)-len(prefix)
        selected_ids.append(row.get('id'))
    if not rows:
        raise ValueError("No complete examples fit the token/length budget")
    if audit is not None:
        if any(not isinstance(x,str) or not x for x in selected_ids) or len(set(selected_ids)) != len(selected_ids):
            raise ValueError('Selected training examples require unique IDs')
        audit.update(by_country={k:dict(v) for k,v in sorted(counts.items())},
                     selected_ids_sha256=hashlib.sha256(json.dumps(sorted(selected_ids),ensure_ascii=False).encode()).hexdigest())
    return rows, used


def validate_training_rows(raw):
    if not raw or any(r.get("synthetic_fixture", True) or r.get("split") != "train" for r in raw):
        raise ValueError("Only real train-split exports may be trained")
    if any(r.get("review_status") not in {None, "approved"} for r in raw):
        raise ValueError("Unreviewed imported candidates cannot be trained")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("model")
    p.add_argument("output")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--token-budget", type=int, required=True, help="Same total input token ceiling for every condition")
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=1)
    a = p.parse_args()
    if a.token_budget < 1 or a.max_length < 2 or a.epochs < 1:
        raise ValueError("Positive token budget, length >=2 and epochs required")
    raw = [json.loads(x) for x in Path(a.data).read_text().splitlines() if x.strip()]
    validate_training_rows(raw)
    import random
    import torch
    import transformers
    import accelerate
    from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, set_seed
    manifest=training_manifest(a.data,a.model,a.output,
        {'seed':a.seed,'token_budget':a.token_budget,'max_length':a.max_length,'epochs':a.epochs,
         'learning_rate':2e-5,'gradient_accumulation_steps':8,'batch_size':1,'save_steps':10},
        {'torch':torch.__version__,'transformers':transformers.__version__,'accelerate':accelerate.__version__})
    set_seed(a.seed)
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    if not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError("Model must provide a chat template and EOS token")
    tokenizer.pad_token = tokenizer.eos_token
    audit = {}
    rows, used = select_examples(tokenizer, raw, a.token_budget, a.max_length, a.seed, audit)
    def collate(batch):
        width = max(len(r["input_ids"]) for r in batch)
        return {"input_ids": torch.tensor([r["input_ids"]+[tokenizer.pad_token_id]*(width-len(r["input_ids"])) for r in batch]),
                "labels": torch.tensor([r["labels"]+[-100]*(width-len(r["labels"])) for r in batch]),
                "attention_mask": torch.tensor([[1]*len(r["input_ids"])+[0]*(width-len(r["input_ids"])) for r in batch])}
    model = AutoModelForCausalLM.from_pretrained(a.model)
    args = TrainingArguments(output_dir=a.output, seed=a.seed, data_seed=a.seed,
        num_train_epochs=a.epochs, per_device_train_batch_size=1, gradient_accumulation_steps=8,
        learning_rate=2e-5, report_to=[], save_strategy="steps", save_steps=10, save_total_limit=2, logging_steps=10)
    trainer = Trainer(model=model, args=args, train_dataset=rows, data_collator=collate)
    checkpoint=last_complete_checkpoint(a.output);started=time.monotonic()
    try:
        training = trainer.train(resume_from_checkpoint=checkpoint)
    except BaseException as exc:
        with Path(a.output,'training-attempts.jsonl').open('a') as f:
            f.write(json.dumps({'checkpoint':checkpoint,'elapsed_seconds':time.monotonic()-started,
                                'state':'interrupted','error_type':type(exc).__name__})+'\n')
        raise
    with Path(a.output,'training-attempts.jsonl').open('a') as f:
        f.write(json.dumps({'checkpoint':checkpoint,'elapsed_seconds':time.monotonic()-started,'state':'trained'})+'\n')
    trainer.save_model(a.output)
    tokenizer.save_pretrained(a.output)
    Path(a.output, "data_budget.json").write_text(json.dumps({"input_tokens_per_epoch": used,
        "supervised_tokens_per_epoch": sum(sum(x != -100 for x in r["labels"]) for r in rows),
        "examples": len(rows), "requested_budget": a.token_budget, "epochs": a.epochs,
        "seed": a.seed, "torch": torch.__version__,
        "base_model": a.model, "dataset_sha256": manifest['dataset_sha256'],
        "max_length": a.max_length, "learning_rate": 2e-5, "gradient_accumulation_steps": 8,
        "per_device_train_batch_size": 1, "device": str(args.device),
        "training_runtime_seconds": training.metrics.get("train_runtime"),
        "training_attempts_wall_seconds":sum(json.loads(line)['elapsed_seconds'] for line in Path(a.output,'training-attempts.jsonl').read_text().splitlines()),
        "selection_audit": audit}, indent=2))


if __name__ == "__main__":
    main()
