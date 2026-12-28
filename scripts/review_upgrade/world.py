"""Checkpointed multi-agent synthetic worlds. Measurements are model outputs, not human norms."""
import argparse
import fcntl
import hashlib
import json
import random
import sqlite3
from pathlib import Path

CONDITIONS=('full','memory_only','static','shuffled_history','no_interaction')


def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))


def parse_response(text):
    text=text.strip()
    if text.startswith('```') and text.endswith('```'):
        first,sep,body=text.partition('\n')
        if not sep or first.lower() not in ('```','```json'):raise ValueError('Invalid fenced JSON response')
        text=body[:-3].strip()
    try:result=json.loads(text)
    except (json.JSONDecodeError,TypeError):raise ValueError('Model returned invalid JSON; world checkpoint preserved') from None
    validate(result)
    return result


def schedule(seed,agents,rounds):
    if agents<4 or agents%2 or rounds<1:raise ValueError('agents must be even and >=4; rounds must be positive')
    rng=random.Random(seed);ids=list(range(agents));rng.shuffle(ids);plan=[]
    for turn in range(rounds):
        for i in range(agents//2):plan.append((turn,ids[i],ids[-1-i]))
        ids=[ids[0],ids[-1],*ids[1:-1]]
    return plan


def validate(result):
    if not isinstance(result,dict) or not isinstance(result.get('utterance'),str) or not result['utterance'].strip():raise ValueError('Model must return a nonempty utterance')
    if type(result.get('acceptance')) not in (int,float) or not 0<=result['acceptance']<=1:raise ValueError('Model must return acceptance in [0,1]')
    if type(result.get('expected_others')) not in (int,float) or not 0<=result['expected_others']<=1:raise ValueError('Model must return expected_others in [0,1]')


def run_world(config,output,generate):
    condition=config['condition'];seed=config['seed'];n=config['agents'];rounds=config['rounds']
    if condition not in CONDITIONS:raise ValueError('Invalid condition')
    plan=schedule(seed,n,rounds)
    if len(config['personas'])!=n or not config['topic'] or not config['language']:raise ValueError('Missing world setup')
    seeds=config.get('seed_agents',[])
    if not isinstance(seeds,list) or len(set(seeds))!=len(seeds) or any(type(i) is not int or not 0<=i<n for i in seeds):raise ValueError('Invalid seed agents')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    lock=(output/'.world.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:lock.close();raise RuntimeError('World is already running') from None
    db=sqlite3.connect(output/'world.sqlite')
    try:
        db.executescript('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT); CREATE TABLE IF NOT EXISTS events (step INTEGER PRIMARY KEY,payload TEXT NOT NULL); CREATE TABLE IF NOT EXISTS probes (phase TEXT, actor INTEGER, scope TEXT, payload TEXT NOT NULL, PRIMARY KEY(phase,actor,scope));')
        fingerprint=hashlib.sha256(canonical({'config':config,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}).encode()).hexdigest()
        row=db.execute("SELECT value FROM meta WHERE key='fingerprint'").fetchone()
        if row and row[0]!=fingerprint:raise ValueError('World configuration or code changed; use a new directory')
        with db:db.execute("INSERT OR IGNORE INTO meta VALUES ('fingerprint',?)",(fingerprint,))
        rng=random.Random(seed);initial=[.75 if i in seeds else .25 for i in range(n)] if seeds else [rng.choice([.25,.75]) for _ in range(n)]
        states=[{'acceptance':initial[i],'expected_others':.5,'memory':[]} for i in range(n)]
        def probes(phase):
            for actor,state in enumerate(states):
                for scope,question in config.get('probes',{}).items():
                    if db.execute('SELECT 1 FROM probes WHERE phase=? AND actor=? AND scope=?',(phase,actor,scope)).fetchone():continue
                    payload={'topic':config['topic'],'language':config['language'],'actor':actor,'persona':config['personas'][actor],
                             'own_acceptance':state['acceptance'],'own_expected_others':state['expected_others'],
                             'visible_history':state['memory'][-4:], 'current_dialogue':[], 'probe':question,
                             'instruction':'Respond to the new situation. This probe does not change your state.'}
                    result=generate(payload,seed*1000000+actor*10+list(config['probes']).index(scope));validate(result)
                    with db:db.execute('INSERT INTO probes VALUES (?,?,?,?)',(phase,actor,scope,canonical(result)))
        probes('pre')
        existing={s:json.loads(p) for s,p in db.execute('SELECT step,payload FROM events')}
        for step,(round_no,a,b) in enumerate(plan):
            if step in existing:
                for actor,state in existing[step]['states_after'].items():states[int(actor)]=state
                continue
            events=[];new={}
            if condition!='no_interaction':
                for actor,partner in ((a,b),(b,a)):
                    before=states[actor];history=before['memory'][-4:] if condition in ('full','memory_only','shuffled_history') else []
                    if condition=='shuffled_history':
                        pool=[m for k,s in enumerate(states) if k not in (actor,partner) for m in s['memory']]
                        history=pool[-4:]
                    payload={'topic':config['topic'],'language':config['language'],'round':round_no,'actor':actor,'partner':partner,
                             'persona':config['personas'][actor],'own_acceptance':before['acceptance'],'own_expected_others':before['expected_others'],
                             'visible_history':history,'current_dialogue':events}
                    result=generate(payload,seed*1000000+step*n+actor);validate(result)
                    events.append({'speaker':actor,'utterance':result['utterance']})
                    updated=dict(before)
                    if condition in ('full','shuffled_history') and (history or len(events)>1):
                        updated['acceptance']=result['acceptance'];updated['expected_others']=result['expected_others']
                    new[str(actor)]=updated
                for actor in (a,b):
                    item=new[str(actor)];item['memory']=(item['memory']+[{'partner':b if actor==a else a,'turns':events}])[-8:] if condition in ('full','memory_only','shuffled_history') else []
            record={'step':step,'round':round_no,'participants':[a,b],'turns':events,'states_after':new}
            with db:db.execute('INSERT INTO events VALUES (?,?)',(step,canonical(record)))
            for actor,state in new.items():states[int(actor)]=state
            print(f'[{condition} world {seed}] interaction {step+1}/{len(plan)}',flush=True)
        probes('post')
        report={'world_seed':seed,'condition':condition,'seed_agents':seeds,'pair_fingerprint':hashlib.sha256(canonical({k:v for k,v in config.items() if k!='condition'}).encode()).hexdigest(),
                'country':config.get('country','NOT_SPECIFIED'),'language':config['language'],'topic':config['topic'],
                'split':config.get('split','pilot'),'family_id':config.get('family_id','unspecified'),
                'model_manifest_sha256':config.get('model_manifest_sha256'),
                'probes':config.get('probes',{}),'initial_acceptance':initial,
                'final_acceptance':[s['acceptance'] for s in states], 'expected_others':[s['expected_others'] for s in states],
                'interactions':len(plan),'warning':'Synthetic model-reported states; not a human or population measurement. Greedy decoding: seeds vary schedules, and initialization only when no fixed seed agents are supplied; no sampling randomness.'}
        (output/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        return report
    finally:db.close();lock.close()


class LocalModel:
    def __init__(self,base):
        import torch
        from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM,AutoModelForImageTextToText
        if not torch.cuda.is_available():raise RuntimeError('CUDA required')
        self.torch=torch;self.tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True)
        cfg=AutoConfig.from_pretrained(base,local_files_only=True)
        cls=AutoModelForCausalLM if cfg.model_type=='olmo3' else AutoModelForImageTextToText
        self.model=cls.from_pretrained(base,dtype=torch.bfloat16,device_map={'':0},local_files_only=True).eval()
    def __call__(self,payload,seed):
        self.torch.manual_seed(seed)
        messages=[{'role':'system','content':'You are an AI-simulated participant. Return one JSON object with utterance, acceptance (0 to 1), and expected_others (0 to 1). Acceptance is your support for answering yes to the topic question: 0 opposes and 1 supports. expected_others estimates others’ support for that same yes answer. Preserve disagreement if appropriate. Do not claim to represent real people.'},
                  {'role':'user','content':canonical(payload)}]
        prompt=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=self.tokenizer(prompt,return_tensors='pt').to('cuda')
        with self.torch.inference_mode():result=self.model.generate(**inputs,max_new_tokens=256,do_sample=False,pad_token_id=self.tokenizer.eos_token_id)
        text=self.tokenizer.decode(result[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True).strip()
        return parse_response(text)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--base',required=True);p.add_argument('--output',required=True);p.add_argument('--expected-base-manifest-sha256');a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text())
    manifest=Path(a.base)/'nge-model-manifest.json'
    if not manifest.is_file():raise ValueError('Pinned model manifest required')
    if a.expected_base_manifest_sha256 and hashlib.sha256(manifest.read_bytes()).hexdigest()!=a.expected_base_manifest_sha256:raise ValueError('Base model does not match verified prior training')
    from scripts.cloud.run import sha
    for name,expected in json.loads(manifest.read_text())['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(Path(a.base)/name)!=expected:raise ValueError('Model file mismatch')
    cfg['model_manifest_sha256']=hashlib.sha256(manifest.read_bytes()).hexdigest()
    model=LocalModel(a.base);run_world(cfg,a.output,model)
