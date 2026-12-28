"""LoRA training and batched inference for the pinned Qwen3.5 model."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import uuid


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


class TokenizerView:
    def __init__(self,tokenizer):self.tokenizer=tokenizer
    def apply_chat_template(self,*args,**kwargs):
        messages=args[0]
        if 'gemma4' in str(self.tokenizer.name_or_path).lower().replace('-','') and messages and messages[-1]['role']=='assistant' and not kwargs.get('add_generation_prompt',False):
            rendered=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=False,enable_thinking=False)
            marker='<|turn>model\n';pos=rendered.rfind(marker)
            if pos<0:raise ValueError('Gemma assistant marker missing')
            pos+=len(marker)
            rendered=rendered[:pos]+'<|channel>thought\n<channel|>'+rendered[pos:]
            return self.tokenizer(rendered,add_special_tokens=False)['input_ids']
        return self.tokenizer.apply_chat_template(*args,**kwargs,enable_thinking=False,return_dict=False)


def read(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def load_base(path):
    import torch
    from transformers import AutoModelForImageTextToText,BitsAndBytesConfig
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU is required')
    if 'exaone45-33b' in str(path):
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
        return AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,quantization_config=quant,device_map={'':0},local_files_only=True)
    return AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,local_files_only=True).to('cuda')


def last_checkpoint(path):
    from transformers.trainer_utils import get_last_checkpoint
    while checkpoint:=get_last_checkpoint(str(path)):
        p=Path(checkpoint)
        required=('adapter_model.safetensors','adapter_config.json','optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json')
        try:
            state=json.loads((p/'trainer_state.json').read_text());valid=type(state.get('global_step')) is int and state['global_step']>0
        except (OSError,ValueError,AttributeError):valid=False
        if valid and all((p/f).is_file() for f in required):return checkpoint
        p.rename(p.with_name(p.name+'.incomplete.'+uuid.uuid4().hex))
    return None


def train(data,base,out,cfg):
    import torch,transformers,peft,accelerate
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
    from transformers import AutoTokenizer,Trainer,TrainingArguments,set_seed
    from scripts.train_sft import select_examples,validate_training_rows
    rows=read(data);validate_training_rows(rows);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    manifest={'dataset_sha256':sha(data),'base_manifest_sha256':sha(Path(base)/'nge-model-manifest.json'),
              'config':cfg,'code_sha256':sha(__file__),'torch':torch.__version__,
              'transformers':transformers.__version__,'peft':peft.__version__,'accelerate':accelerate.__version__}
    m=out/'training-manifest.json'
    if m.exists() and json.loads(m.read_text())!=manifest:raise ValueError('Training inputs changed; use a new output')
    if not m.exists():
        if any(out.iterdir()):raise ValueError('Existing output has no training manifest')
        m.write_text(json.dumps(manifest,indent=2)+'\n')
    if (out/'data_budget.json').exists():return
    set_seed(cfg['seed'])
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True);tokenizer.pad_token=tokenizer.eos_token
    audit={};selected,used=select_examples(TokenizerView(tokenizer),rows,cfg['token_budget'],cfg['max_length'],cfg['seed'],audit)
    def collate(batch):
        width=max(len(r['input_ids']) for r in batch)
        return {'input_ids':torch.tensor([r['input_ids']+[tokenizer.pad_token_id]*(width-len(r['input_ids'])) for r in batch]),
                'labels':torch.tensor([r['labels']+[-100]*(width-len(r['labels'])) for r in batch]),
                'attention_mask':torch.tensor([[1]*len(r['input_ids'])+[0]*(width-len(r['input_ids'])) for r in batch])}
    model=load_base(base);model.config.use_cache=False
    if cfg['precision']=='nf4':model=prepare_model_for_kbit_training(model)
    lora=LoraConfig(r=cfg['lora_rank'],lora_alpha=cfg['lora_alpha'],lora_dropout=cfg['lora_dropout'],
        target_modules=(r'.*\.(q_proj|k_proj|v_proj|o_proj)' if cfg['model_id'].startswith('allenai/')
                        else r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj)'),task_type='CAUSAL_LM')
    model=get_peft_model(model,lora)
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not trainable:raise ValueError('No language-model LoRA parameters selected')
    args=TrainingArguments(output_dir=str(out),seed=cfg['seed'],data_seed=cfg['seed'],num_train_epochs=cfg['epochs'],
        per_device_train_batch_size=cfg['batch_size'],gradient_accumulation_steps=cfg['gradient_accumulation_steps'],
        learning_rate=cfg['learning_rate'],bf16=True,report_to=[],save_strategy='steps',save_steps=10,save_total_limit=2,
        logging_steps=10,remove_unused_columns=False)
    trainer=Trainer(model=model,args=args,train_dataset=selected,data_collator=collate)
    checkpoint=last_checkpoint(out);started=time.monotonic()
    result=trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(out))
    report={'examples':len(selected),'input_tokens':used,
            'supervised_tokens':sum(sum(v!=-100 for v in r['labels']) for r in selected),
            'selection_audit':audit,'trainable_parameters':trainable,'train_runtime_seconds':result.metrics.get('train_runtime'),
            'attempt_wall_seconds':time.monotonic()-started,'resumed_from':checkpoint,
            'gpu':torch.cuda.get_device_name(0),'gpu_peak_bytes':torch.cuda.max_memory_allocated()}
    (out/'data_budget.json').write_text(json.dumps(report,indent=2)+'\n')


def prediction_checkpoint(path,manifest,rows):
    path=Path(path);meta=Path(str(path)+'.manifest.json')
    if meta.exists() and json.loads(meta.read_text())!=manifest:raise ValueError('Prediction inputs changed')
    if not meta.exists():
        if path.exists():raise ValueError('Prediction output has no manifest')
        meta.write_text(json.dumps(manifest,indent=2)+'\n')
    done=[];complete=[]
    if path.exists():
        content=path.read_bytes();lines=[x for x in content.splitlines() if x.strip()];partial=False
        for i,line in enumerate(lines):
            try:row=json.loads(line)
            except (json.JSONDecodeError,UnicodeDecodeError):
                if i!=len(lines)-1:raise ValueError('Corrupted prediction checkpoint') from None
                partial=True;break
            done.append(row['item_id']);complete.append(line)
        if len(done)!=len(set(done)) or not set(done)<={x['item_id'] for x in rows}:raise ValueError('Invalid prediction IDs')
        if partial or (content and not content.endswith(b'\n')):
            preserved=path.with_name(path.name+'.incomplete.'+uuid.uuid4().hex);path.rename(preserved)
            path.write_bytes(b''.join(line+b'\n' for line in complete))
    return set(done)


def predict(base,adapter,name,cfg,dest,limit=None):
    import torch,transformers,peft
    from transformers import AutoTokenizer
    from peft import PeftModel
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True);tokenizer.pad_token=tokenizer.eos_token;tokenizer.padding_side='left'
    model=load_base(base)
    if adapter:model=PeftModel.from_pretrained(model,adapter,is_trainable=False)
    model.eval();dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    inputs=[(f'outputs/benchmarks/losona-prepared-v1/{c}.jsonl',f'{name}-{c}.jsonl',128) for c in ('naive','norm_informed','no_history')]
    inputs.append(('outputs/pipeline-v1/socialdial-evalset/contexts.jsonl',f'{name}-socialdial.jsonl',16))
    adapter_hash=sha(Path(adapter)/'adapter_model.safetensors') if adapter else None
    for source,filename,max_new in inputs:
        rows=read(source)
        if limit is not None:rows=rows[:limit]
        if not rows or any(r.get('split')!='test' or r.get('synthetic_fixture',True) for r in rows):raise ValueError('Non-fixture test contexts required')
        if len({r['item_id'] for r in rows})!=len(rows):raise ValueError('Duplicate test IDs')
        manifest={'base_manifest_sha256':sha(Path(base)/'nge-model-manifest.json'),'adapter_sha256':adapter_hash,
                  'input_sha256':sha(source),'max_new_tokens':max_new,'batch_size':cfg['inference_batch_size'],
                  'limit':limit,
                  'code_sha256':sha(__file__),'transformers':transformers.__version__,'peft':peft.__version__,
                  'decoding':'greedy; thinking disabled'}
        path=dest/filename;done=prediction_checkpoint(path,manifest,rows);pending=[r for r in rows if r['item_id'] not in done]
        with path.open('a') as f,torch.inference_mode():
            for i in range(0,len(pending),cfg['inference_batch_size']):
                batch=pending[i:i+cfg['inference_batch_size']]
                if any(any(m['role'] not in {'system','user'} for m in r['messages']) for r in batch):raise ValueError('Hidden answer in test messages')
                prompts=[tokenizer.apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False) for r in batch]
                encoded=tokenizer(prompts,padding=True,return_tensors='pt').to('cuda')
                output=model.generate(**encoded,do_sample=False,max_new_tokens=max_new,pad_token_id=tokenizer.eos_token_id)
                texts=tokenizer.batch_decode(output[:,encoded['input_ids'].shape[1]:],skip_special_tokens=True)
                for r,response in zip(batch,texts):
                    f.write(json.dumps({'item_id':r['item_id'],'country':r['country'],'cluster_id':r['cluster_id'],
                        'model':name,'synthetic_fixture':False,'response':response},ensure_ascii=False)+'\n')
                f.flush()
                print(f'{filename}: {min(i+len(batch),len(pending))}/{len(pending)} new',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['train','predict']);p.add_argument('--base',required=True)
    p.add_argument('--config',required=True);p.add_argument('--data');p.add_argument('--output',required=True)
    p.add_argument('--name');p.add_argument('--adapter');p.add_argument('--limit',type=int);a=p.parse_args();cfg=json.loads(Path(a.config).read_text())
    if a.action=='train':
        if not a.data:p.error('--data required')
        train(a.data,a.base,a.output,cfg)
    else:
        if not a.name:p.error('--name required')
        if a.limit is not None and a.limit<1:p.error('--limit must be positive')
        predict(a.base,a.adapter,a.name,cfg,a.output,a.limit)
