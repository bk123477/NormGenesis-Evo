"""Audit stored SocialDial predictions without new model calls."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from scripts.benchmarks.judge_losona import read_index
from scripts.benchmarks.score_socialdial import classify, score
from scripts.cloud.compare_models import verified, sha


def analyze(index_path, gold_path):
    index=json.loads(Path(index_path).read_text())['models']
    gold=read_index(gold_path); result=[]
    for identity,path in index.items():
        root=Path(path);manifest=json.loads((root/'backup-manifest.json').read_text())['files']
        done=json.loads(verified(root,'complete.json',manifest).read_text())
        if done['status']!='gpu_predictions_complete' or done['socialdial_gold_sha256']!=sha(gold_path):raise ValueError('Unverified or mismatched evaluation')
        models={}
        for condition in ('base','evo','memory_only','evo_no_history','state_only','static','evo_context_free','normgenesis','normdial','soda'):
            name=f'predictions/{condition}-socialdial.jsonl'
            if name not in manifest:continue
            preds=read_index(verified(root,name,manifest))
            if preds.keys()!=gold.keys():raise ValueError('Mismatched item IDs')
            budget=f'models/{condition}/data_budget.json'
            exposure=json.loads(verified(root,budget,manifest).read_text()) if budget in manifest else None
            scored=score(gold,preds);matrix=scored['confusion']
            models[condition]={'accuracy':scored['accuracy'],'ci95':scored['ci95'],'confusion':matrix,
                'invalid_outputs':sum(v for k,v in matrix.items() if k.endswith('->invalid')),
                'training_exposure':{k:exposure.get(k) for k in ('examples','input_tokens','supervised_tokens','train_runtime_seconds','gpu_peak_bytes')} if exposure else None}
        base=read_index(verified(root,'predictions/base-socialdial.jsonl',manifest))
        for condition,info in models.items():
            if condition=='base':continue
            preds=read_index(verified(root,f'predictions/{condition}-socialdial.jsonl',manifest))
            info['paired_vs_base']=score(gold,preds,base)['paired_accuracy_delta']
            transitions=Counter()
            for item,g in gold.items():
                a=classify(base[item]['response'])==g['label'];b=classify(preds[item]['response'])==g['label']
                transitions[f'base_{int(a)}_condition_{int(b)}']+=1
            info['base_to_condition_correctness']=dict(transitions)
        result.append({'model':identity,'source_backup':str(root),'conditions':models})
    return {'benchmark':'Adapted SocialDial Chinese binary classification','items':len(gold),
            'class_counts':dict(Counter(g['label'] for g in gold.values())),'models':result,
            'warning':'Descriptive exploratory diagnostics, not dialogue or population validation; pairwise intervals unadjusted.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--index',default='outputs/cloud-results-extra/combined-socialdial.json');p.add_argument('--gold',default='outputs/pipeline-v1/socialdial-evalset/gold.jsonl');p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output);report=analyze(a.index,a.gold);out.mkdir(parents=True,exist_ok=False)
    (out/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['model','condition','accuracy','invalid_outputs','examples','input_tokens','supervised_tokens','paired_vs_base']);w.writeheader()
        for model in report['models']:
            for condition,r in model['conditions'].items():
                exposure=r['training_exposure'] or {};delta=r.get('paired_vs_base',{})
                w.writerow({'model':model['model'],'condition':condition,'accuracy':r['accuracy'],'invalid_outputs':r['invalid_outputs'],
                            'examples':exposure.get('examples'),'input_tokens':exposure.get('input_tokens'),
                            'supervised_tokens':exposure.get('supervised_tokens'),'paired_vs_base':delta.get('estimate')})
    print(json.dumps({'models':len(report['models']),'output':str(out)}))

if __name__=='__main__':main()
