"""Offline paper audit of frozen results; no model, API, or GPU calls."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import random
import re
import sqlite3
import statistics as stats
from scripts.cloud import backup,run

MODELS=('qwen35-4b','olmo3-7b')
JUDGES=('qwen/qwen3.8-flash','nvidia/nemotron-3.5-lightning')
ROOT=Path('outputs')


def read(path):return json.loads(Path(path).read_text())
def lines(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def index(path):return {r['item_id']:r for r in lines(path)}
def database(path):
    path=Path(path);wal=path.with_name(path.name+'-wal')
    if wal.exists() and wal.stat().st_size:raise ValueError(f'Uncheckpointed database: {path}')
    return sqlite3.connect(f'file:{path.resolve()}?mode=ro&immutable=1',uri=True)


def shared_topic_interval(rows,repetitions=4000):
    """Resample the same translated topic across countries, seeds and cells."""
    grouped=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for r in rows:
        if r['value'] is not None:grouped[r['topic']][r['country']][r.get('seed',0)].append(r['value'])
    if not grouped:return {'mean':None,'ci95':None,'topics':0}
    values=[stats.mean(stats.mean(stats.mean(v) for v in seeds.values()) for seeds in country.values()) for _,country in sorted(grouped.items())]
    rng=random.Random(42);boot=sorted(stats.mean(rng.choices(values,k=len(values))) for _ in range(repetitions))
    return {'mean':stats.mean(values),'ci95':[boot[int(.025*repetitions)],boot[int(.975*repetitions)]],
            'topics':len(values),'warning':'Exploratory percentile interval over only three translated topics; seeds are repeated measurements, not new topics.'}


def vote_score(choice,side):
    if choice=='unrateable':return None
    if choice=='tie':return .5
    return float(choice==side)


def transfer_audit(folder):
    folder=Path(folder);backup.verify(folder)
    key=index(folder/'packet/private/key.jsonl');items=index(folder/'packet/items.jsonl')
    votes=defaultdict(dict);summary=read(folder/'scores/summary.json');pair_summary=read(folder/'judge/summary.json')
    for r in lines(folder/'judge/judgments.jsonl'):
        pair=votes[(r['item_id'],r['judge'])]
        if r['swapped'] in pair:raise ValueError('Duplicate vote')
        pair[r['swapped']]=r['choice_original_order']
    rows=[];identity=defaultdict(Counter)
    for (item,judge),pair in sorted(votes.items()):
        if set(pair)!={False,True}:raise ValueError('Incomplete order pair')
        k=key[item];same=items[item]['candidate_A']==items[item]['candidate_B']
        a,b=[vote_score(pair[s],k['full_side']) for s in (False,True)]
        consistent=pair[False]==pair[True] and a is not None
        if same:
            identity[judge]['items']+=1
            for v in pair.values():identity[judge][v]+=1
        topic=re.fullmatch(r'(US|CN|KR)-ai-(\d+)',k['cluster_id'])
        if topic is None:raise ValueError('Unknown translated family')
        rows.append({'item_id':k['source_item_id'],'topic':topic[2],'country':k['country'],'judge':judge,
            'identical':same,'consistent':consistent,'conditional':a if consistent else None,
            'order_average':(a+b)/2 if a is not None and b is not None else None,
            'lower':((a if a is not None else 0)+(b if b is not None else 0))/2,
            'upper':((a if a is not None else 1)+(b if b is not None else 1))/2,
            'vote0':pair[False],'vote1':pair[True]})
    return {'scores':summary,'pair_summary':pair_summary,'identity':dict(identity),'rows':rows}


def analyze():
    final=ROOT/'review-upgrade/world-final-report-v1';backup.verify(final)
    sources=read(final/'inputs.json')
    for name,digest in sources['backups'].items():
        p=Path(name);backup.verify(p)
        if run.sha(p/'backup-manifest.json')!=digest:raise ValueError('Final report source changed')
    for name,digest in sources['behavior_comparisons'].items():
        if run.sha(name)!=digest:raise ValueError('Behavior comparison changed')
    worlds=[];recoveries=[];training=[];transfer=[];behavior=[];predictions=[]
    for p in sorted((ROOT/'world-results').iterdir()):
        if '.incoming.' in p.name or not (p/'summary.json').exists():continue
        backup.verify(p);s=read(p/'summary.json')
        with database(p/'world.sqlite') as d:
            events=[json.loads(v) for v, in d.execute('select payload from events order by step')]
            probes=[(a,b,c,json.loads(v)) for a,b,c,v in d.execute('select phase,actor,scope,payload from probes')]
        if len(events)!=16 or len(probes)!=32:raise ValueError('Incomplete world')
        model=p.name.split('-'+s['country']+'-',1)[0]
        worlds.append({'path':str(p),'model':model,**s,'turns':sum(len(e['turns']) for e in events),
            'initial_mean':stats.mean(s['initial_acceptance']),'final_mean':stats.mean(s['final_acceptance']),
            'final_variance':stats.pvariance(s['final_acceptance']),
            'probes':[{'phase':a,'actor':b,'scope':c,**v} for a,b,c,v in probes]})
        logs=p/'generation-attempts.jsonl';valid={};invalid=0;failed=set();reminded=set();constrained=set()
        if logs.exists():
            for r in lines(logs):
                key=(r['payload_sha256'],r['seed'])
                if r['status']=='invalid':invalid+=1;failed.add(key)
                else:
                    valid[key]=r
                    if r.get('prompt_variant')=='schema_reminder' or r.get('reused_prompt_variant')=='schema_reminder':reminded.add(key)
                    if r.get('constrained_json'):constrained.add(key)
        recoveries.append({'world':p.name,'model':model,'country':s['country'],'split':s['split'],'condition':s['condition'],
            'has_log':logs.exists(),'logged_successful_payloads':len(valid),'invalid_attempts':invalid,'format_failed_payloads':len(failed),
            'schema_reminder_success':len(reminded),'constrained_success':len(constrained),
            'nonoriginal_or_recovered':sum(r.get('status')!='valid' or r.get('format_attempt',0) not in (None,0) for r in valid.values())})
    if len(worlds)!=126:raise ValueError('Expected 126 complete worlds')
    for p in sorted((ROOT/'world-training-results').iterdir()):
        if '.incoming.' in p.name or not (p/'complete.json').exists():continue
        backup.verify(p);info=read(p/'complete.json')
        for view in ('history','no_history'):
            for seed in (41,42):
                b=read(p/f'{view}-{seed}/data_budget.json');m=read(p/f'{view}-{seed}/training-manifest.json')
                training.append({'model':info['model'],'condition':info['condition'],'view':view,'seed':seed,
                    'examples':b['examples'],'input_tokens':b['input_tokens'],'supervised_tokens':b['supervised_tokens'],
                    'runtime_seconds':b['train_runtime_seconds'],'gpu_peak_gib':b['gpu_peak_bytes']/2**30,'config':m['config']})
    all_votes=defaultdict(Counter);pooled=defaultdict(list);identity=defaultdict(Counter);comparisons=[]
    for p in sorted((ROOT/'world-ai-judgments').iterdir()):
        if not (p/'backup-manifest.json').exists():continue
        model,seed,contrast=re.fullmatch(r'(qwen35-4b|olmo3-7b)-(41|42)-(.+)',p.name).groups()
        a=transfer_audit(p)
        for judge,report in a['scores']['judges'].items():
            transfer.append({'model':model,'seed':int(seed),'contrast':contrast,'judge':judge,**report})
            all_votes[judge]['included']+=report['included']
            all_votes[judge].update(report['excluded'])
            all_votes[judge]['pair_items']+=36
        for row in a['rows']:
            pooled[(model,contrast,row['judge'])].append({**row,'seed':int(seed)})
        for judge,counts in a['identity'].items():identity[judge].update(counts)
        comparisons.append({'comparison':p.name,'shared_order_consistent':a['pair_summary']['both_order_consistent_items'],
            'judges_agree':a['pair_summary']['judges_agree_items']})
    for (model,contrast,judge),rows in sorted(pooled.items()):
        report={'model':model,'contrast':contrast,'judge':judge,'seeds':sorted({r['seed'] for r in rows})}
        for field in ('conditional','order_average','lower','upper'):
            report[field]=shared_topic_interval([{'topic':r['topic'],'country':r['country'],'seed':r['seed'],'value':r[field]} for r in rows])
        report.update(pair_items=len(rows),included=sum(r['consistent'] for r in rows),identical=sum(r['identical'] for r in rows))
        comparisons_key=f'{model}/{contrast}/{judge}'
        report['key']=comparisons_key
        # Preserve per-item values for exclusion and translated-topic sensitivity checks.
        report['items']=rows
        pooled[(model,contrast,judge)]=report
    for model in MODELS:
        for seed in (41,42):
            p=ROOT/f'world-eval-results/{model}-{seed}';backup.verify(p)
            for v in sorted(p.iterdir()):
                if not (v/'predictions.jsonl').exists():continue
                r=lines(v/'predictions.jsonl')
                if len(r)!=36:raise ValueError('Incomplete predictions')
                predictions.append({'model':model,'seed':seed,'variant':v.name,'items':36,
                    'unique_responses':len({x['response'] for x in r}),'mean_characters':stats.mean(len(x['response']) for x in r)})
    behavior_counts=defaultdict(Counter);behavior_agreement=Counter()
    for p in sorted((ROOT/'world-behavior').iterdir()):
        if not p.is_dir() or not (p/'summary.json').exists():continue
        backup.verify(p);s=read(p/'summary.json');r=lines(p/'judgments.jsonl')
        model=p.name.split('-'+s['country']+'-',1)[0];pairs=defaultdict(dict)
        if len(r)!=64:raise ValueError('Incomplete behavior annotations')
        for row in r:
            key=(model,row['judge'],row['scope'],row['phase']);behavior_counts[key][row['stance']]+=1
            pairs[(row['phase'],row['actor'],row['scope'])][row['judge']]=row['stance']
        for votes in pairs.values():
            if set(votes)!=set(JUDGES):raise ValueError('Missing behavior judge')
            behavior_agreement['items']+=1;behavior_agreement['agree']+=int(votes[JUDGES[0]]==votes[JUDGES[1]])
        behavior.append({'world':p.name,'model':model,'country':s['country'],'seed':s['world_seed'],'condition':s['condition']})
    costs=defaultdict(lambda:{'raw_responses':0,'billed_usd':0,'successful_cached_calls':0,'recovery_records':0})
    for parent,phase in [('world-ai-judgments','transfer'),('world-behavior','behavior')]:
        for p in (ROOT/parent).glob('*/'+('judge/run.sqlite' if phase=='transfer' else 'run.sqlite')):
            with database(p) as d:
                for value, in d.execute('select response from raw_responses'):
                    r=json.loads(value);usage=r.get('usage',{});cost=usage.get('cost')
                    if isinstance(cost,(int,float)):
                        costs[phase]['raw_responses']+=1;costs[phase]['billed_usd']+=cost
                costs[phase]['successful_cached_calls']+=d.execute('select count(*) from calls').fetchone()[0]
                if d.execute("select 1 from sqlite_master where type='table' and name='recovery_audit'").fetchone():
                    costs[phase]['recovery_records']+=d.execute('select count(*) from recovery_audit').fetchone()[0]
    return {'analysis_code_sha256':run.sha(__file__),'source_final_manifest_sha256':run.sha(final/'backup-manifest.json'),'worlds':worlds,'training':training,
        'transfer':transfer,'pooled_transfer':list(pooled.values()),'judge_coverage':{j:dict(v) for j,v in all_votes.items()},
        'identical_candidate_votes':{j:dict(v) for j,v in identity.items()},'pair_judge_agreement':comparisons,
        'behavior':behavior,'behavior_label_counts':[{'model':m,'judge':j,'scope':s,'phase':p,**dict(v)} for (m,j,s,p),v in behavior_counts.items()],
        'behavior_agreement':dict(behavior_agreement),'generation_recovery':recoveries,'predictions':predictions,
        'api_costs':dict(costs),'warnings':['Exploratory post hoc audit. No human results.',
          'Only three translated transfer topics and one world topic per split; no causal population or general scaling inference.',
          'Cached/legacy generation has incomplete recovery logging; missing logs do not mean zero failures.']}


def write_csv(path,rows):
    if not rows:return
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main(output):
    out=Path(output)
    if out.exists():raise ValueError('Preserve existing analysis; use a new output directory')
    report=analyze();out.mkdir(parents=True)
    (out/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    for name in ('training','predictions','generation_recovery'):
        write_csv(out/f'{name}.csv',[{k:v for k,v in r.items() if k!='config'} for r in report[name]])
    summary=[]
    for r in report['pooled_transfer']:
        summary.append({k:r[k] for k in ('model','contrast','judge','pair_items','included','identical')}|
            {k:r[k]['mean'] for k in ('conditional','order_average','lower','upper')})
    write_csv(out/'transfer_sensitivity.csv',summary)
    backup.create(out);backup.verify(out)
    print(json.dumps({'output':str(out),'worlds':len(report['worlds']),'adapters':len(report['training']),
        'transfer_judge_rows':len(report['transfer']),'behavior_worlds':len(report['behavior'])}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();main(a.output)
