"""AI-authored transfer probes against verified world-trained adapters."""
import argparse
import json
from pathlib import Path
import unicodedata
from scripts.cloud import backup
from scripts.cloud.run import sha
from scripts.cloud.learner import prediction_checkpoint

SYSTEM='Respond naturally in the language of the current dialogue. Respect the conversation and the current context; clarification or disagreement may be appropriate. Write only the next response.'


def read_index(path):
    rows=[json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ids=[r['item_id'] for r in rows]
    if not ids or len(set(ids))!=len(ids):raise ValueError('Missing or duplicate item IDs')
    return {r['item_id']:r for r in rows}


def retrieve(segments,query):
    if not isinstance(segments,list) or not segments or any(not isinstance(s,str) or not s.strip() for s in segments):raise ValueError('Invalid retrieval segments')
    if not isinstance(query,str) or not query.strip():raise ValueError('Invalid retrieval query')
    def grams(text):
        text=''.join(c for c in unicodedata.normalize('NFKC',text).casefold() if c.isalnum())
        return {text[i:i+2] for i in range(len(text)-1)} if len(text)>1 else {text}
    query_grams=grams(query)
    def similarity(segment):
        candidate=grams(segment)
        return 2*len(query_grams & candidate)/max(1,len(query_grams)+len(candidate))
    return max(segments,key=similarity)


def inputs(contexts,base,cohort,view,seed,input_view):
    contexts=Path(contexts);base=Path(base);cohort=Path(cohort)
    origin=json.loads((contexts.parent/'manifest.json').read_text())
    if not origin.get('origin','').startswith('AI') or origin.get('human_reviewed') is not False:
        raise ValueError('Explicitly AI-authored, unreviewed evaluation manifest required')
    records=read_index(contexts)
    for r in records.values():
        if r.get('split')!='test' or not r.get('history') or not r.get('current'):raise ValueError('Invalid AI test contexts')
        segments=r.get('history_segments')
        if not isinstance(segments,list) or len(segments)<2 or any(not isinstance(s,str) or not s.strip() for s in segments) or '\n'.join(segments)!=r['history'] or r.get('relevant_history') not in segments:
            raise ValueError('Missing retrieval segments or AI-authored oracle')
    backup.verify(cohort);done=json.loads((cohort/'complete.json').read_text())
    if done.get('status')!='world_training_complete':raise ValueError('Incomplete training cohort')
    manifest=base/'nge-model-manifest.json'
    if sha(manifest)!=done['base_manifest_sha256']:raise ValueError('Base differs from training')
    info=json.loads(manifest.read_text())
    for name,digest in info['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(base/name)!=digest:raise ValueError('Base weights changed')
    if view not in ('history','no_history','base') or input_view not in ('history','no_history','retrieved_history','relevant_history'):raise ValueError('Invalid view')
    adapter=None if view=='base' else cohort/f'{view}-{seed}'
    if adapter:
        train=json.loads((adapter/'training-manifest.json').read_text());budget=json.loads((adapter/'data_budget.json').read_text())
        selection=json.loads((cohort/'selection/manifest.json').read_text())
        if (train['base_manifest_sha256']!=done['base_manifest_sha256'] or train['config']['seed']!=seed or not budget['examples']
            or budget['selection_audit']['selected_ids_sha256']!=selection['selected_ids_sha256']
            or train['dataset_sha256']!=selection['data_sha256'][f'{view}.jsonl']):
            raise ValueError('Adapter provenance differs')
    fingerprint={'contexts_sha256':sha(contexts),'origin_manifest_sha256':sha(contexts.parent/'manifest.json'),
                 'base_manifest_sha256':done['base_manifest_sha256'],'training_backup_sha256':sha(cohort/'backup-manifest.json'),
                 'adapter_sha256':sha(adapter/'adapter_model.safetensors') if adapter else None,
                 'training_view':view,'training_seed':seed if adapter else None,'input_view':input_view,
                 'code_sha256':sha(__file__),'decoding':'greedy; 128 new tokens; no truncation',
                 'origin':'AI-authored contexts, AI-generated predictions; not human data'}
    return records,adapter,fingerprint


def infer(contexts,base,cohort,view,seed,input_view,out):
    records,adapter,manifest=inputs(contexts,base,cohort,view,seed,input_view)
    out=Path(out);out.mkdir(parents=True,exist_ok=True);meta=out/'manifest.json';pred=out/'predictions.jsonl'
    if meta.exists() and json.loads(meta.read_text())!=manifest:raise ValueError('Inference inputs changed')
    if not meta.exists():
        if pred.exists():raise ValueError('Predictions without provenance')
        meta.write_text(json.dumps(manifest,indent=2)+'\n')
    done=prediction_checkpoint(pred,manifest,list(records.values()));remaining=[r for r in records.values() if r['item_id'] not in done]
    complete=out/'complete.json'
    if complete.exists() and (remaining or json.loads(complete.read_text())['predictions_sha256']!=sha(pred)):raise ValueError('Completed predictions changed')
    if not remaining:
        if not complete.exists():complete.write_text(json.dumps({'predictions_sha256':sha(pred),'items':len(records)})+'\n')
        return
    import torch
    from transformers import AutoTokenizer,AutoConfig,AutoModelForCausalLM,AutoModelForImageTextToText
    from peft import PeftModel
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True);cfg=AutoConfig.from_pretrained(base,local_files_only=True)
    cls=AutoModelForCausalLM if cfg.model_type=='olmo3' else AutoModelForImageTextToText
    model=cls.from_pretrained(base,dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    if adapter:model=PeftModel.from_pretrained(model,adapter,is_trainable=False)
    model.eval()
    with pred.open('a',encoding='utf-8') as f,torch.inference_mode():
        for i,r in enumerate(remaining,1):
            history=(r['history'] if input_view=='history' else None if input_view=='no_history' else
                     retrieve(r['history_segments'],r['current']) if input_view=='retrieved_history' else r['relevant_history'])
            content=json.dumps({'history':history,'current':r['current']},ensure_ascii=False)
            messages=[{'role':'system','content':SYSTEM},{'role':'user','content':content}]
            text=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            encoded=tokenizer(text,return_tensors='pt').to('cuda')
            generated=model.generate(**encoded,do_sample=False,max_new_tokens=128,pad_token_id=tokenizer.eos_token_id)
            response=tokenizer.decode(generated[0,encoded['input_ids'].shape[1]:],skip_special_tokens=True).strip()
            if not response:raise ValueError('Empty model response; checkpoint retained')
            f.write(json.dumps({'item_id':r['item_id'],'country':r['country'],'cluster_id':r['cluster_id'],'response':response,
                                'retrieved_matches_ai_oracle':history==r['relevant_history'] if input_view=='retrieved_history' else None},ensure_ascii=False)+'\n');f.flush()
            print(f'[{view}/{input_view}/{seed}] {len(done)+i}/{len(records)}',flush=True)
    complete.write_text(json.dumps({'predictions_sha256':sha(pred),'items':len(records)})+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--contexts',required=True);p.add_argument('--base',required=True);p.add_argument('--cohort',required=True)
    p.add_argument('--view',choices=['base','history','no_history'],required=True);p.add_argument('--seed',type=int,default=41)
    p.add_argument('--input-view',choices=['history','no_history','retrieved_history','relevant_history'],default='history');p.add_argument('--output',required=True);a=p.parse_args()
    infer(a.contexts,a.base,a.cohort,a.view,a.seed,a.input_view,a.output)
