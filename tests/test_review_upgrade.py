import json
import pytest
from scripts.review_upgrade.ai_cases import build
from scripts.review_upgrade.audit import analyze


def test_ai_cases_are_paired_and_labeled(tmp_path):
    out=tmp_path/'pilot';build(out)
    items=[json.loads(x) for x in (out/'contexts.jsonl').read_text().splitlines()]
    manifest=json.loads((out/'manifest.json').read_text())
    assert len(items)==36 and len({r['item_id'] for r in items})==36
    assert manifest['human_reviewed'] is False and manifest['origin'].startswith('AI')
    with pytest.raises(FileExistsError):build(out)


def test_audit_rejects_wrong_gold(tmp_path):
    gold=tmp_path/'gold';gold.write_text('{"item_id":"x","label":"adherence"}\n')
    root=tmp_path/'backup';root.mkdir()
    (root/'complete.json').write_text(json.dumps({'status':'gpu_predictions_complete','socialdial_gold_sha256':'wrong'}))
    from scripts.cloud.run import sha
    (root/'backup-manifest.json').write_text(json.dumps({'files':{'complete.json':sha(root/'complete.json')}}))
    idx=tmp_path/'index';idx.write_text(json.dumps({'models':{'model':str(root)}}))
    with pytest.raises(ValueError,match='mismatched'):analyze(idx,gold)


def test_ai_judge_validation_rejects_invalid_choice():
    from scripts.review_upgrade.ai_judge import validate
    validate({'choice':'A','reason':'Context fits'})
    with pytest.raises(ValueError):validate({'choice':'invented','reason':'x'})


def test_ai_judge_checkpoint_and_order_normalization(tmp_path,monkeypatch):
    from scripts.review_upgrade import ai_judge
    packet=tmp_path/'packet';packet.mkdir()
    (packet/'items.jsonl').write_text(json.dumps({'item_id':'E1','context':'context','candidate_A':'a','candidate_B':'b'})+'\n')
    configs=[]
    for name in ('model1','model2'):
        path=tmp_path/name;path.write_text(json.dumps({'backend':'api','model':name}));configs.append(path)
    calls=[]
    class FakeBackend:
        def __init__(self,c,db):self.model=c['model']
        def call(self,kind,payload,instruction):
            calls.append((self.model,payload['candidate_A']))
            return {'choice':'A' if payload['candidate_A']=='a' else 'B','reason':'test'}
    monkeypatch.setattr(ai_judge,'Backend',FakeBackend)
    output=tmp_path/'results';ai_judge.run(packet,configs,output);ai_judge.run(packet,configs,output)
    results=[json.loads(x) for x in (output/'judgments.jsonl').read_text().splitlines()]
    assert len(calls)==4 and len(results)==4
    assert {r['choice_original_order'] for r in results}=={'A'}
    summary=json.loads((output/'summary.json').read_text())
    assert summary['judge_agreement_rate']==1 and summary['both_order_consistent_items']==1
    from scripts.review_upgrade.ai_score import score
    (packet/'private').mkdir()
    (packet/'private/key.jsonl').write_text(json.dumps({'item_id':'E1','source_item_id':'source','country':'KR','cluster_id':'f','full_side':'A'})+'\n')
    scored=tmp_path/'scored';score(packet,output/'judgments.jsonl',scored)
    assert json.loads((scored/'summary.json').read_text())['judges']['model1']['estimate']['win_rate']==1


def test_ai_judge_order_disagreement_is_not_a_vote():
    from scripts.review_upgrade.ai_judge import summarize
    rows=[{'item_id':'e','judge':'m1','swapped':False,'choice_original_order':'A'},
          {'item_id':'e','judge':'m1','swapped':True,'choice_original_order':'B'},
          {'item_id':'e','judge':'m2','swapped':False,'choice_original_order':'A'},
          {'item_id':'e','judge':'m2','swapped':True,'choice_original_order':'A'}]
    result=summarize(rows,['m1','m2'])
    assert result['by_judge']['m1']['order_disagreements']==1
    assert result['judge_agreement_rate'] is None


def test_ai_factorial_reports_missing_families_and_no_false_claims(tmp_path):
    import csv
    from scripts.review_upgrade.ai_cases import build
    from scripts.review_upgrade.ai_factorial import analyze
    cases=tmp_path/'cases';build(cases)
    contexts=[json.loads(x) for x in (cases/'contexts.jsonl').read_text().splitlines()]
    score=tmp_path/'scores.csv'
    with score.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['item_id','country','cluster_id','score']);w.writeheader()
        for r in contexts:
            if r['cluster_id']=='US-ai-01':
                w.writerow({'item_id':r['item_id'],'country':r['country'],'cluster_id':r['cluster_id'],
                            'score':1 if (r['history_type'],r['scope_type'])==('negotiated','same') else .5})
    result=analyze(cases/'contexts.jsonl',score,repetitions=100)
    assert result['interaction']==.5 and result['families_by_country']=={'US':1}
    assert set(result['countries_without_complete_families'])=={'KR','CN'}


def test_world_judging_packet_scores_and_resumes_without_network(tmp_path,monkeypatch):
    from scripts.review_upgrade import world_judge_suite as suite
    from scripts.review_upgrade.ai_cases import build
    from scripts.cloud import backup
    cases=tmp_path/'cases';build(cases);contexts=cases/'contexts.jsonl'
    predictions=[]
    for name in ('left','right'):
        folder=tmp_path/name;folder.mkdir();p=folder/'predictions.jsonl'
        records=[json.loads(x) for x in contexts.read_text().splitlines()]
        p.write_text(''.join(json.dumps({'item_id':r['item_id'],'country':r['country'],'cluster_id':r['cluster_id'],'response':name})+'\n' for r in records))
        (folder/'manifest.json').write_text(json.dumps({'contexts_sha256':suite.run.sha(contexts),'base_manifest_sha256':'same'}))
        (folder/'complete.json').write_text(json.dumps({'predictions_sha256':suite.run.sha(p)}));predictions.append(p)
    cfg=[]
    for name in ('judge1','judge2'):
        p=tmp_path/name;p.write_text('{}');cfg.append(p)
    monkeypatch.setattr(suite,'CONFIGS',cfg)
    calls=[]
    def fake_judge(packet,configs,out):
        calls.append(1);out.mkdir(exist_ok=True)
        items=[json.loads(x) for x in (packet/'items.jsonl').read_text().splitlines()]
        rows=[{'item_id':r['item_id'],'judge':judge,'swapped':swap,'choice_original_order':'tie'}
              for r in items for judge in ('j1','j2') for swap in (False,True)]
        (out/'judgments.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    monkeypatch.setattr(suite.ai_judge,'run',fake_judge)
    dest=tmp_path/'judge';suite.run_one(contexts,*predictions,dest);backup.verify(dest)
    suite.run_one(contexts,*predictions,dest);backup.verify(dest)
    assert len(calls)==1
    assert json.loads((dest/'factorial-judge-1.json').read_text())['interaction']==0


def test_world_resume_and_no_interaction(tmp_path):
    from scripts.review_upgrade.world import run_world
    cfg={'condition':'full','seed':42,'agents':4,'rounds':2,'topic':'test','language':'en','personas':['p']*4}
    calls=[]
    def generate(payload,seed):
        calls.append(payload)
        if len(calls)==3:raise RuntimeError('interrupt')
        return {'utterance':'test','acceptance':.7,'expected_others':.6}
    with pytest.raises(RuntimeError,match='interrupt'):run_world(cfg,tmp_path/'w',generate)
    def finish(payload,seed):
        calls.append(payload);return {'utterance':'test','acceptance':.7,'expected_others':.6}
    result=run_world(cfg,tmp_path/'w',finish)
    assert result['interactions']==4 and len(calls)==9
    run_world({**cfg,'condition':'no_interaction'},tmp_path/'none',lambda *_:pytest.fail('no interaction must not generate'))
    with pytest.raises(ValueError,match='changed'):run_world({**cfg,'seed':43},tmp_path/'w',finish)


def test_world_model_json_parser_accepts_only_valid_object():
    from scripts.review_upgrade.world import parse_response
    payload={'utterance':'x','acceptance':.5,'expected_others':.5}
    assert parse_response('```json\n'+json.dumps(payload)+'\n```')==payload
    with pytest.raises(ValueError):parse_response('prefix '+json.dumps(payload))
    with pytest.raises(ValueError):parse_response('{"utterance":"x"}')


def test_world_probe_pairs_and_world_level_analysis(tmp_path):
    from scripts.review_upgrade.world import run_world
    from scripts.review_upgrade.world_analysis import analyze
    from scripts.review_upgrade.world_packets import prepare
    from scripts.cloud import backup
    config={'condition':'full','seed':1,'agents':4,'rounds':2,'topic':'test','language':'en',
            'personas':['p']*4,'probes':{'same':'question'}}
    def fake(payload,seed):
        return {'utterance':'response','acceptance':.7 if payload['visible_history'] else .3,'expected_others':.5}
    left=[];right=[]
    for seed in (1,2):
        for condition,target in [('full',left),('no_interaction',right)]:
            path=tmp_path/f'{condition}-{seed}'
            run_world({**config,'condition':condition,'seed':seed},path,fake);backup.create(path);target.append(path)
    report=analyze(left,right,repetitions=100)
    assert report['worlds']==2 and report['mean_difference']>0
    with pytest.raises(ValueError,match='matching'):
        analyze(left,right[:1],repetitions=100)
    packet=tmp_path/'packet';prepare(left,right,'same',packet)
    assert len((packet/'packet/items.jsonl').read_text().splitlines())==8
    assert json.loads((packet/'private-inputs/provenance.json').read_text())['origin']=='AI-simulated world probes'
    with pytest.raises(ValueError,match='match except'):
        prepare(left,[right[1],right[0]],'same',tmp_path/'bad')


def test_world_initial_seed_intervention_and_guard(tmp_path):
    from scripts.review_upgrade.world import run_world
    cfg={'condition':'no_interaction','seed':1,'agents':4,'rounds':1,'topic':'x','language':'en',
         'personas':['p']*4,'seed_agents':[0,1]}
    result=run_world(cfg,tmp_path/'world',lambda *_:pytest.fail('no interaction'))
    assert result['initial_acceptance']==[.75,.75,.25,.25]
    with pytest.raises(ValueError,match='seed agents'):
        run_world({**cfg,'seed_agents':[0,0]},tmp_path/'bad',lambda *_:None)


def test_world_exposure_counts_actual_seed_contacts_without_claiming_transmission(tmp_path):
    from scripts.review_upgrade.world import run_world
    from scripts.review_upgrade.world_exposure import analyze
    from scripts.cloud.backup import create
    cfg={'condition':'full','seed':2,'agents':4,'rounds':3,'topic':'test','language':'en',
         'personas':['p']*4,'seed_agents':[0]}
    path=tmp_path/'world';run_world(cfg,path,lambda *_:{'utterance':'x','acceptance':.7,'expected_others':.5});create(path)
    result=analyze(path)
    assert result['nonseed_agents_with_direct_contact']==3
    assert len(result['direct_contact_events'])==3
    assert 'not verified information transmission' in result['warning']


def test_world_behavior_ai_labels_resume_and_do_not_leak_private_state(tmp_path,monkeypatch):
    from scripts.review_upgrade.world import run_world
    from scripts.review_upgrade import world_behavior
    from scripts.cloud import backup
    cfg={'condition':'full','seed':2,'agents':4,'rounds':1,'topic':'yes?','language':'en',
         'personas':['private']*4,'seed_agents':[0],'probes':{'same':'what now?'}}
    path=tmp_path/'world';run_world(cfg,path,lambda *_:{'utterance':'visible','acceptance':.7,'expected_others':.5});backup.create(path)
    configs=[]
    for model in ('j1','j2'):
        p=tmp_path/model;p.write_text(json.dumps({'backend':'api','model':model}));configs.append(p)
    calls=[]
    class Fake:
        def __init__(self,c,db):pass
        def call(self,kind,payload,instruction):
            calls.append(payload);return {'stance':'supports_yes','reason':'visible reply'}
    monkeypatch.setattr(world_behavior,'Backend',Fake)
    output=tmp_path/'labels';world_behavior.run(path,configs,output);world_behavior.run(path,configs,output)
    assert len(calls)==16 and all(set(x)=={'topic','situation','utterance'} for x in calls)
    assert json.loads((output/'summary.json').read_text())['origin'].startswith('AI-judged')


def test_world_behavior_statistics_pair_complete_worlds(tmp_path,monkeypatch):
    from scripts.review_upgrade.world import run_world
    from scripts.review_upgrade import world_behavior,world_behavior_stats
    from scripts.cloud import backup
    config={'condition':'full','seed':1,'agents':4,'rounds':2,'topic':'yes?','language':'en','country':'US',
            'personas':['p']*4,'seed_agents':[0],'probes':{'same':'question'}}
    def generate(payload,seed):return {'utterance':'yes' if payload['visible_history'] else 'no','acceptance':.5,'expected_others':.5}
    class Fake:
        def __init__(self,c,db):pass
        def call(self,kind,payload,instruction):return {'stance':'supports_yes' if payload['utterance']=='yes' else 'opposes_yes','reason':'text'}
    monkeypatch.setattr(world_behavior,'Backend',Fake)
    configs=[]
    for judge in ('j1','j2'):
        p=tmp_path/judge;p.write_text(json.dumps({'backend':'api','model':judge}));configs.append(p)
    sides={'full':[],'no_interaction':[]}
    for seed in (1,2):
        for condition in sides:
            world=tmp_path/f'{condition}-{seed}';run_world({**config,'condition':condition,'seed':seed},world,generate);backup.create(world)
            dest=tmp_path/f'{condition}-{seed}-behavior';world_behavior.run(world,configs,dest);backup.create(dest);sides[condition].append(dest)
    result=world_behavior_stats.analyze(sides['full'],sides['no_interaction'],'j1',repetitions=100)
    assert result['paired_worlds']==2 and result['difference']>0


def test_world_export_uses_only_past_visible_conversation_and_train_split(tmp_path):
    from scripts.review_upgrade.world import run_world
    from scripts.review_upgrade.world_export import export
    from scripts.review_upgrade.world_split_audit import audit
    from scripts.cloud import backup
    cfg={'condition':'full','seed':1,'agents':4,'rounds':2,'topic':'topic','language':'en','country':'US',
         'personas':['PRIVATE']*4,'split':'train','family_id':'f','model_manifest_sha256':'a'*64}
    world=tmp_path/'world'
    run_world(cfg,world,lambda *_:{'utterance':'hello','acceptance':.8,'expected_others':.4});backup.create(world)
    test=tmp_path/'test';run_world({**cfg,'split':'test','family_id':'other','topic':'different'},test,lambda *_:{'utterance':'x','acceptance':.5,'expected_others':.5});backup.create(test)
    report=tmp_path/'audit.json';report.write_text(json.dumps(audit([world,test])))
    output=tmp_path/'export';export([world],output,report)
    history=[json.loads(x) for x in (output/'history.jsonl').read_text().splitlines()]
    nohistory=[json.loads(x) for x in (output/'no_history.jsonl').read_text().splitlines()]
    assert len(history)==8 and [x['id'] for x in history]==[x['id'] for x in nohistory]
    assert all(a['messages'][-1]==b['messages'][-1] for a,b in zip(history,nohistory))
    assert 'PRIVATE' not in (output/'history.jsonl').read_text() and 'acceptance' not in (output/'history.jsonl').read_text()
    assert any(json.loads(x['messages'][1]['content'])['prior_public_encounters'] for x in history)
    pilot=tmp_path/'pilot';run_world({**cfg,'split':'pilot'},pilot,lambda *_:{'utterance':'x','acceptance':.5,'expected_others':.5});backup.create(pilot)
    with pytest.raises(ValueError,match='absent from'):export([pilot],tmp_path/'bad',report)


def test_world_training_keeps_matching_targets_across_training_seeds(tmp_path,monkeypatch):
    import sys,types
    from scripts.review_upgrade import world_train
    from scripts.cloud import learner
    base=tmp_path/'base';base.mkdir()
    (base/'nge-model-manifest.json').write_text(json.dumps({'files':{},'model_id':'test','revision':'r'}))
    export=tmp_path/'export';export.mkdir()
    rows=[{'id':str(i),'split':'train','synthetic_fixture':False,'country':'US',
           'messages':[{'role':'user','content':'h'}, {'role':'assistant','content':str(i)}]} for i in range(4)]
    for name in ('history.jsonl','no_history.jsonl'):
        (export/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (export/'manifest.json').write_text(json.dumps({'outputs_sha256':{n:world_train.sha(export/n) for n in ('history.jsonl','no_history.jsonl')}}))
    class Tokenizer:
        def apply_chat_template(self,messages,**kwargs):return list(range(len(messages)*4))
    monkeypatch.setitem(sys.modules,'transformers',types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a,**k:Tokenizer())))
    selection=tmp_path/'selected';world_train.select(export,base,selection,100,30,42)
    target=json.loads((selection/'manifest.json').read_text())['selected_ids_sha256']
    def fake_train(data,base,out,cfg):
        from pathlib import Path
        Path(out).mkdir()
        (Path(out)/'data_budget.json').write_text(json.dumps({'examples':4,'selection_audit':{'selected_ids_sha256':target}}))
    monkeypatch.setattr(learner,'train',fake_train)
    for seed in (41,42):world_train.train(selection,base,'history',seed,tmp_path/f'run-{seed}')
    with pytest.raises(ValueError,match='changed'):
        (selection/'history.jsonl').write_text('changed');world_train.train(selection,base,'history',43,tmp_path/'bad')


def test_world_split_audit_rejects_cross_split_family_and_flags_exact_overlap(tmp_path):
    from scripts.review_upgrade.world import run_world
    from scripts.review_upgrade.world_split_audit import audit
    from scripts.cloud import backup
    cfg={'condition':'full','seed':1,'agents':4,'rounds':1,'topic':'same topic','language':'en','country':'US','personas':['p']*4}
    worlds=[]
    for split,family in [('train','f1'),('test','f2')]:
        path=tmp_path/split;run_world({**cfg,'split':split,'family_id':family},path,lambda *_:{'utterance':'x','acceptance':.5,'expected_others':.5});backup.create(path);worlds.append(path)
    result=audit(worlds);assert not result['pass_exact'] and len(result['exact_cross_split_topics'])==1


def test_world_eval_leakage_detects_normalized_exact_target_overlap(tmp_path):
    from scripts.review_upgrade.world_eval_leakage import audit
    cases=tmp_path/'cases';cases.write_text(json.dumps({'item_id':'i','split':'test','history':'Private History','current':'A new question'})+'\n')
    dataset=tmp_path/'history.jsonl';dataset.write_text(json.dumps({'id':'train1','messages':[{'role':'assistant','content':'  private   history '}]})+'\n')
    result=audit([dataset],cases)
    assert not result['pass_exact'] and result['exact_matches'][0]['evaluation_fields'][0]['item_id']=='i'
    cases.write_text(json.dumps({'item_id':'i','split':'test','history':'filler\nPrivate History','history_segments':['filler','Private History'],'relevant_history':'Private History','current':'A new question'})+'\n')
    result=audit([dataset],cases)
    assert not result['pass_exact'] and {x['field'] for x in result['exact_matches'][0]['evaluation_fields']}=={'relevant_history','history_segments[1]'}


def test_dataset_suite_requires_all_worlds_and_freezes_outputs(tmp_path,monkeypatch):
    import os
    from scripts.review_upgrade import world_data_suite
    from scripts.review_upgrade.world import run_world
    from scripts.cloud import backup
    monkeypatch.setattr(world_data_suite,'MODELS',('qwen35-4b',));monkeypatch.setattr(world_data_suite,'SEEDS',(41,))
    from scripts.review_upgrade.ai_cases import build
    cases=tmp_path/'ai-cases';build(cases);monkeypatch.setattr(world_data_suite,'EVAL_CASES',cases/'contexts.jsonl')
    prior=tmp_path/'prior/models/evo';prior.mkdir(parents=True)
    (prior/'training-manifest.json').write_text(json.dumps({'base_manifest_sha256':'a'*64}))
    monkeypatch.setattr(world_data_suite.full_study,'existing_backup',lambda *args:tmp_path/'prior')
    configs=tmp_path/'configs/review_upgrade';configs.mkdir(parents=True)
    for country in ('kr','us','cn'):
        for split in ('train','test'):
            cfg={'condition':'full','seed':41,'agents':4,'rounds':1,'language':'en',
                 'country':country.upper(),'family_id':f'{country}-{split}','split':split,
                 'topic':f'{split} topic {country}','personas':['p']*4,'model_manifest_sha256':'a'*64}
            (configs/f'world-{country}-{split}.json').write_text(json.dumps(cfg))
            for condition in ('full','memory_only'):
                path=tmp_path/'outputs/world-results'/f'qwen35-4b-{country}-{split}-{condition}-41'
                run_world({**cfg,'condition':condition},path,lambda *_:{'utterance':'x','acceptance':.5,'expected_others':.5})
                backup.create(path)
    previous=os.getcwd()
    try:
        os.chdir(tmp_path);world_data_suite.prepare(tmp_path/'out');world_data_suite.prepare(tmp_path/'out')
    finally:os.chdir(previous)
    assert json.loads((tmp_path/'out/dataset-manifest.json').read_text())['worlds']==12
    assert (tmp_path/'out/qwen35-4b-full/history.jsonl').is_file()


def test_world_analysis_suite_writes_verified_reports(tmp_path,monkeypatch):
    import os
    from scripts.review_upgrade import world_analysis_suite as suite
    from scripts.review_upgrade.world import run_world
    from scripts.cloud import backup
    monkeypatch.setattr(suite,'MODELS',('qwen35-4b',));monkeypatch.setattr(suite,'SEEDS',(41,42))
    monkeypatch.setattr(suite,'CONTROLS',('memory_only',))
    monkeypatch.setattr(suite.world_data_suite,'prepare',lambda _:None)
    configs=tmp_path/'configs/review_upgrade';configs.mkdir(parents=True)
    for country in ('kr','us','cn'):
        cfg={'seed':41,'agents':4,'rounds':1,'language':'en','country':country.upper(),
             'family_id':f'{country}-test','split':'test','topic':'test','personas':['p']*4,
             'seed_agents':[0],'probes':{'same':'a','shift':'b'}}
        (configs/f'world-{country}-test.json').write_text(json.dumps(cfg))
        for condition in ('full','memory_only'):
            for seed in (41,42):
                path=tmp_path/'outputs/world-results'/f'qwen35-4b-{country}-test-{condition}-{seed}'
                run_world({**cfg,'condition':condition,'seed':seed},path,lambda *_:{'utterance':'x','acceptance':.5,'expected_others':.5});backup.create(path)
    previous=os.getcwd()
    try:
        os.chdir(tmp_path);suite.prepare(tmp_path/'analysis');suite.prepare(tmp_path/'analysis')
    finally:os.chdir(previous)
    assert (tmp_path/'analysis/qwen35-4b-kr-vs-memory_only-same-acceptance.json').is_file()
    assert json.loads((tmp_path/'analysis/summary.json').read_text())['world_backups']==12


def test_world_backup_reuse_checks_code_and_config(tmp_path,monkeypatch):
    import shutil
    from scripts.review_upgrade import world,world_suite
    from scripts.cloud import backup
    stage=tmp_path/'stage'; (stage/'scripts/review_upgrade').mkdir(parents=True)
    shutil.copyfile(world.__file__,stage/'scripts/review_upgrade/world.py')
    monkeypatch.setattr(world_suite,'STAGE',stage)
    cfg={'condition':'full','seed':1,'agents':4,'rounds':1,'topic':'test','language':'en','personas':['p']*4}
    h='a'*64;path=tmp_path/'result'
    world.run_world({**cfg,'model_manifest_sha256':h},path,lambda *_:{'utterance':'x','acceptance':.5,'expected_others':.5})
    backup.create(path)
    assert world_suite.completed(path,cfg,h)
    with pytest.raises(ValueError,match='setup'):world_suite.completed(path,{**cfg,'seed':2},h)


def test_world_suite_stops_before_next_job_on_failure(tmp_path,monkeypatch):
    import os
    from scripts.review_upgrade import world_suite
    (tmp_path/'outputs/cloud-results').mkdir(parents=True)
    (tmp_path/'configs/review_upgrade').mkdir(parents=True)
    (tmp_path/'configs/review_upgrade/world-pilot.json').write_text(json.dumps({'condition':'full','country':'KR','family_id':'KR-pilot'}))
    prior=tmp_path/'prior/models/evo';prior.mkdir(parents=True)
    (prior/'training-manifest.json').write_text(json.dumps({'base_manifest_sha256':'a'*64}))
    monkeypatch.setattr(world_suite,'ROOT',tmp_path)
    monkeypatch.setattr(world_suite,'prepare',lambda:None)
    monkeypatch.setattr(world_suite.full_study,'existing_backup',lambda *args:tmp_path/'prior')
    calls=[]
    def fail(*args):calls.append(args);raise RuntimeError('simulated failure')
    monkeypatch.setattr(world_suite,'execute',fail)
    previous=os.getcwd()
    try:
        with pytest.raises(RuntimeError,match='simulated failure'):world_suite.main('instance',1.98)
    finally:os.chdir(previous)
    assert len(calls)==1


def test_world_suite_unconfirmed_stop_prevents_gpu_start(tmp_path,monkeypatch):
    from scripts.review_upgrade import world_suite
    monkeypatch.setattr(world_suite,'completed',lambda *args:False)
    def unconfirmed(_):raise RuntimeError('Earlier Brev stop was not confirmed')
    monkeypatch.setattr(world_suite.launch,'previous_cost',unconfirmed)
    starts=[];monkeypatch.setattr(world_suite.launch,'run',lambda *args,**kw:starts.append(args))
    with pytest.raises(RuntimeError,match='stop was not confirmed'):
        world_suite.execute('instance',1.98,'qwen35-4b',{'condition':'full','seed':1,'family_id':'KR-pilot'},'a'*64,tmp_path/'result')
    assert starts==[]


def test_world_training_suite_verifies_selection_and_all_runs(tmp_path,monkeypatch):
    from scripts.review_upgrade import world_train_suite as suite
    from scripts.cloud import backup
    stage=tmp_path/'stage';dataset=stage/'data/qwen35-4b-full';dataset.mkdir(parents=True)
    (dataset/'manifest.json').write_text('{}');(stage/'bundle.json').write_text('{}')
    monkeypatch.setattr(suite,'STAGE',stage)
    output=tmp_path/'result';selection=output/'selection';selection.mkdir(parents=True)
    for n in ('history.jsonl','no_history.jsonl'):(selection/n).write_text('{}\n')
    hashes={n:suite.run.sha(selection/n) for n in ('history.jsonl','no_history.jsonl')}
    sel={'base_manifest_sha256':'a'*64,'source_export_sha256':suite.run.sha(dataset/'manifest.json'),
         'data_sha256':hashes,'selected_ids_sha256':'b'*64}
    (selection/'manifest.json').write_text(json.dumps(sel))
    for view in suite.VIEWS:
        for seed in suite.SEEDS:
            run=output/f'{view}-{seed}';run.mkdir()
            (run/'data_budget.json').write_text(json.dumps({'selection_audit':{'selected_ids_sha256':'b'*64}}))
            (run/'training-manifest.json').write_text(json.dumps({'config':{'seed':seed},'base_manifest_sha256':'a'*64,'dataset_sha256':hashes[f'{view}.jsonl']}))
            (run/'adapter_model.safetensors').write_bytes(b'fake')
    (output/'complete.json').write_text(json.dumps({'model':'qwen35-4b','condition':'full','base_manifest_sha256':'a'*64,
        'bundle_sha256':suite.run.sha(stage/'bundle.json'),'status':'world_training_complete'}))
    backup.create(output);assert suite.completed(output,'qwen35-4b','full','a'*64)
    with pytest.raises(ValueError,match='differs'):
        suite.completed(output,'qwen35-4b','memory_only','a'*64)


def test_world_training_suite_stops_when_cohort_fails(tmp_path,monkeypatch):
    import os
    from scripts.review_upgrade import world_train_suite as suite,world_data_suite
    (tmp_path/'outputs/cloud-results').mkdir(parents=True)
    prior=tmp_path/'prior/models/evo';prior.mkdir(parents=True)
    (prior/'training-manifest.json').write_text(json.dumps({'base_manifest_sha256':'a'*64}))
    monkeypatch.setattr(suite,'ROOT',tmp_path);monkeypatch.setattr(suite,'prepare',lambda:None)
    monkeypatch.setattr(world_data_suite,'prepare',lambda _:None)
    monkeypatch.setattr(suite.full_study,'existing_backup',lambda *args:tmp_path/'prior')
    calls=[]
    def fail(*args):calls.append(args);raise RuntimeError('cohort failed')
    monkeypatch.setattr(suite,'execute',fail)
    previous=os.getcwd()
    try:
        with pytest.raises(RuntimeError,match='cohort failed'):suite.main('instance',1.98)
    finally:os.chdir(previous)
    assert len(calls)==1


def test_world_evaluation_verifies_all_predictions_and_provenance(tmp_path,monkeypatch):
    from scripts.review_upgrade import world_eval_suite as suite
    from scripts.cloud import backup
    stage=tmp_path/'stage';(stage/'cases').mkdir(parents=True)
    case={'item_id':'x','history_segments':['weather','private reason'],'relevant_history':'private reason','current':'private reason'}
    (stage/'cases/contexts.jsonl').write_text(json.dumps(case)+'\n');(stage/'cases/manifest.json').write_text('{}');(stage/'bundle.json').write_text('{}')
    monkeypatch.setattr(suite,'STAGE',stage)
    cohorts={}
    for condition in ('full','memory_only'):
        path=tmp_path/condition;path.mkdir();(path/'backup-manifest.json').write_text(condition);cohorts[condition]=path
    output=tmp_path/'eval';output.mkdir();base_hash='a'*64
    for name,condition,view,input_view in suite.variants(41):
        folder=output/name;folder.mkdir();(folder/'predictions.jsonl').write_text(json.dumps({'item_id':'x','retrieved_matches_ai_oracle':True if input_view=='retrieved_history' else None})+'\n')
        info={'base_manifest_sha256':base_hash,'contexts_sha256':suite.run.sha(stage/'cases/contexts.jsonl'),
              'origin_manifest_sha256':suite.run.sha(stage/'cases/manifest.json'),
              'training_backup_sha256':suite.run.sha(cohorts[condition]/'backup-manifest.json'),
              'training_view':view,'input_view':input_view,'training_seed':41 if view!='base' else None}
        (folder/'manifest.json').write_text(json.dumps(info))
        (folder/'complete.json').write_text(json.dumps({'predictions_sha256':suite.run.sha(folder/'predictions.jsonl'),'items':1}))
    (output/'complete.json').write_text(json.dumps({'model':'qwen35-4b','seed':41,'base_manifest_sha256':base_hash,
        'bundle_sha256':suite.run.sha(stage/'bundle.json'),'status':'world_eval_complete'}))
    backup.create(output);assert suite.completed(output,'qwen35-4b',41,base_hash,cohorts)
    (output/'full-history/predictions.jsonl').write_text('modified')
    with pytest.raises(ValueError,match='Backup contents'):
        suite.completed(output,'qwen35-4b',41,base_hash,cohorts)


def test_world_inference_requires_ai_origin_and_matching_trained_adapter(tmp_path):
    from scripts.review_upgrade.world_infer import inputs
    from scripts.cloud import backup
    from scripts.cloud.run import sha
    base=tmp_path/'base';base.mkdir();(base/'nge-model-manifest.json').write_text(json.dumps({'files':{},'model_id':'m','revision':'r'}));base_hash=sha(base/'nge-model-manifest.json')
    cases=tmp_path/'cases';cases.mkdir();(cases/'manifest.json').write_text(json.dumps({'origin':'AI-authored','human_reviewed':False}))
    ctx=cases/'contexts.jsonl';ctx.write_text(json.dumps({'item_id':'i','split':'test','history':'f\nh','history_segments':['f','h'],'relevant_history':'h','current':'c'})+'\n')
    cohort=tmp_path/'cohort';adapter=cohort/'history-41';adapter.mkdir(parents=True);(cohort/'selection').mkdir()
    (cohort/'complete.json').write_text(json.dumps({'status':'world_training_complete','base_manifest_sha256':base_hash}))
    (cohort/'selection/manifest.json').write_text(json.dumps({'selected_ids_sha256':'ids','data_sha256':{'history.jsonl':'data'}}))
    (adapter/'training-manifest.json').write_text(json.dumps({'base_manifest_sha256':base_hash,'config':{'seed':41},'dataset_sha256':'data'}))
    (adapter/'data_budget.json').write_text(json.dumps({'examples':4,'selection_audit':{'selected_ids_sha256':'ids'}}))
    (adapter/'adapter_model.safetensors').write_bytes(b'model');backup.create(cohort)
    records,loaded,info=inputs(ctx,base,cohort,'history',41,'history')
    assert loaded==adapter and info['origin'].startswith('AI') and len(records)==1
    (cases/'manifest.json').write_text(json.dumps({'origin':'human','human_reviewed':True}))
    with pytest.raises(ValueError,match='AI-authored'):
        inputs(ctx,base,cohort,'history',41,'history')


def test_retrieval_selects_highest_similarity_and_deterministic_tie():
    from scripts.review_upgrade.world_infer import retrieve
    assert retrieve(['rain','private reason'],'private reason')=='private reason'
    assert retrieve(['aa','bb'],'zz')=='aa'


def test_final_report_requires_verified_sources_and_reuses_only_unchanged(tmp_path,monkeypatch):
    import os
    from scripts.review_upgrade import world_report
    from scripts.cloud import backup
    monkeypatch.setattr(world_report.world_eval_suite,'MODELS',())
    monkeypatch.setattr(world_report.world_behavior_suite,'MODELS',())
    for name in ('world-dataset-v1','world-analysis-v1','retrieval-audit-v1'):
        root=tmp_path/'outputs/review-upgrade'/name;root.mkdir(parents=True)
        (root/'report.json').write_text('{}');backup.create(root)
    old=os.getcwd()
    try:
        os.chdir(tmp_path);out=tmp_path/'report';world_report.prepare(out);world_report.prepare(out)
        assert json.loads((out/'report.json').read_text())['status']=='automated exploratory results only'
        (tmp_path/'outputs/review-upgrade/world-analysis-v1/report.json').write_text('{"changed":true}')
        with pytest.raises(ValueError,match='Backup contents'):world_report.prepare(out)
    finally:os.chdir(old)


def test_full_world_design_covers_models_countries_seeds_and_controls(tmp_path,monkeypatch):
    import os
    from scripts.review_upgrade import world_suite
    (tmp_path/'outputs/cloud-results').mkdir(parents=True)
    configs=tmp_path/'configs/review_upgrade';configs.mkdir(parents=True)
    for name,country in [('world-pilot.json','KR'),('world-us.json','US'),('world-cn.json','CN')]:
        (configs/name).write_text(json.dumps({'condition':'full','country':country,'family_id':country+'-pilot'}))
    for split in ('train','test'):
        for country in ('kr','us','cn'):
            (configs/f'world-{country}-{split}.json').write_text(json.dumps({'condition':'full','country':country.upper(),'split':split,'family_id':country+'-'+split}))
    prior=tmp_path/'prior/models/evo';prior.mkdir(parents=True)
    (prior/'training-manifest.json').write_text(json.dumps({'base_manifest_sha256':'a'*64}))
    monkeypatch.setattr(world_suite,'ROOT',tmp_path);monkeypatch.setattr(world_suite,'prepare',lambda:None)
    monkeypatch.setattr(world_suite.full_study,'existing_backup',lambda *args:tmp_path/'prior')
    calls=[];monkeypatch.setattr(world_suite,'execute',lambda *args:calls.append(args))
    previous=os.getcwd()
    try:world_suite.main('instance',1.98,'full')
    finally:os.chdir(previous)
    assert len(calls)==90
    assert {a[3]['country'] for a in calls}=={'US','CN','KR'}
    assert {a[3]['condition'] for a in calls}=={'full','memory_only','static','shuffled_history','no_interaction'}
    assert len({str(a[-1]) for a in calls})==90
    calls.clear()
    try:world_suite.main('instance',1.98,'dataset')
    finally:os.chdir(previous)
    assert len(calls)==126 and {a[3]['split'] for a in calls}=={'train','test'}
    assert len({str(a[-1]) for a in calls})==126


def test_master_pipeline_stops_on_failed_stage(tmp_path):
    import os,shutil,subprocess
    from pathlib import Path
    source=Path(__file__).resolve().parents[1]/'scripts/review_upgrade/run_world_study.sh'
    target=tmp_path/'scripts/review_upgrade/run_world_study.sh';target.parent.mkdir(parents=True)
    shutil.copyfile(source,target)
    python=tmp_path/'.venv/bin/python';python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$3" >> "$TEST_PIPELINE_LOG"\nif [ "$3" = "$TEST_FAIL_STAGE" ]; then exit 7; fi\n')
    python.chmod(0o755);log=tmp_path/'log'
    env={**os.environ,'TEST_PIPELINE_LOG':str(log),'TEST_FAIL_STAGE':'scripts.review_upgrade.world_data_suite'}
    result=subprocess.run(['/bin/bash',str(target),'instance','1.98'],env=env,capture_output=True,text=True)
    assert result.returncode==7
    assert log.read_text().splitlines()==['scripts.review_upgrade.preflight','scripts.review_upgrade.world_batch_suite','scripts.review_upgrade.world_data_suite']


def test_batch_reuses_completed_worlds_and_stops_after_error(tmp_path,monkeypatch):
    import os
    from scripts.review_upgrade import world_batch_suite as batch
    (tmp_path/'outputs/cloud-results').mkdir(parents=True)
    prior=tmp_path/'prior/models/evo';prior.mkdir(parents=True)
    (prior/'training-manifest.json').write_text(json.dumps({'base_manifest_sha256':'a'*64}))
    monkeypatch.setattr(batch.world,'ROOT',tmp_path);monkeypatch.setattr(batch.world,'MODELS',('m',))
    monkeypatch.setattr(batch.world,'prepare',lambda:None)
    source=tmp_path/'scripts/review_upgrade/world_resident.py';source.parent.mkdir(parents=True);source.write_text('worker')
    class FakeResident:
        def __init__(self,*args):pass
        def close(self):pass
    monkeypatch.setattr(batch,'Resident',FakeResident)
    monkeypatch.setattr(batch,'jobs',lambda:[('m',{'country':'KR','seed':41,'condition':'full'},tmp_path/'done'),('m',{'country':'KR','seed':42,'condition':'full'},tmp_path/'pending')])
    monkeypatch.setattr(batch.world,'completed',lambda dest,*args:dest.name=='done')
    monkeypatch.setattr(batch.full_study,'existing_backup',lambda *args:tmp_path/'prior')
    monkeypatch.setattr(batch.full_study,'require_stopped',lambda *_:None)
    monkeypatch.setattr(batch.launch,'LEDGER',tmp_path/'ledger')
    monkeypatch.setattr(batch.launch,'previous_cost',lambda _:0)
    events=[];monkeypatch.setattr(batch.launch,'run',lambda *a,**kw:events.append(a[1] if a[0]=='brev' else a[0]))
    monkeypatch.setattr(batch.launch,'prepare_remote',lambda *_:None)
    monkeypatch.setattr(batch,'stop_instance',lambda _:events.append('stop'))
    def fail(*args,**kwargs):events.append('world');raise RuntimeError('failed')
    monkeypatch.setattr(batch.world,'execute',fail)
    previous=os.getcwd()
    try:
        with pytest.raises(RuntimeError,match='failed'):batch.main('instance',1.98)
    finally:os.chdir(previous)
    assert events==['start','refresh','copy','copy','world','stop']
    assert json.loads((tmp_path/'ledger').read_text())['state']=='stopped'


def test_backup_milestone_uses_incremental_cost_and_verifies(tmp_path,monkeypatch):
    from scripts.review_upgrade import backup_milestone as milestone
    from scripts.cloud import backup
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(milestone.launch,'previous_cost',lambda _:12)
    root=tmp_path/'outputs/world-results/world';root.mkdir(parents=True)
    (root/'data').write_text('saved');backup.create(root)
    milestone.initialize();milestone.check(29.9)
    assert not milestone.MILESTONE.exists()
    milestone.check(30)
    report=json.loads(milestone.MILESTONE.read_text())
    assert report['estimated_new_usd']==30 and len(report['verified_backups'])==1
    milestone.check(31)
    assert json.loads(milestone.MILESTONE.read_text())==report


def test_resident_reuses_model_without_reusing_world_state():
    import io
    from types import SimpleNamespace
    from scripts.review_upgrade.world_resident import serve
    model=object();calls=[]
    def run(config,output,generate):calls.append((dict(config),output,generate))
    requests=[{'config':{'seed':41},'output':'outputs/a'},{'config':{'seed':42},'output':'outputs/b'}]
    output=io.StringIO()
    serve(io.StringIO(''.join(json.dumps(r)+'\n' for r in requests)),output,SimpleNamespace(run_world=run),model,'hash')
    assert [r[0]['seed'] for r in calls]==[41,42] and all(r[2] is model for r in calls)
    assert all('model_manifest_sha256' not in r['config'] for r in requests)
    assert [json.loads(x)['output'] for x in output.getvalue().splitlines()]==['outputs/a','outputs/b']


def test_world_batch_groups_model_jobs():
    from scripts.review_upgrade.world_batch_suite import jobs
    plan=jobs()
    assert len(plan)==126
    assert len({row[2] for row in plan})==126
    assert [m for m,_,_ in plan[:63]]==['qwen35-4b']*63
    assert [m for m,_,_ in plan[63:]]==['olmo3-7b']*63


def test_resident_json_recovery_preserves_raw_and_uses_longer_limit(tmp_path):
    from types import SimpleNamespace
    from scripts.review_upgrade import world
    from scripts.review_upgrade.world_resident import RetryingModel,extract_response
    valid={'utterance':'hello','acceptance':.5,'expected_others':.5}
    assert extract_response('Here is the answer:\n'+json.dumps(valid),world)==valid
    with pytest.raises(ValueError,match='exactly one'):extract_response(json.dumps(valid)+'\n'+json.dumps(valid),world)
    limits=[];seen_payloads=[]
    class Tokens:
        shape=(3,)
        def __init__(self,text):self.text=text
    class Result:
        def __init__(self,text):self.text=text
        def __getitem__(self,key):return Tokens(self.text)
    def generate(**kwargs):
        limit=kwargs['max_new_tokens'];limits.append(limit)
        return Result('{"utterance":' if limit==256 else json.dumps(valid))
    gpu=SimpleNamespace(generate=generate)
    class Local:
        model=gpu
        tokenizer=SimpleNamespace(decode=lambda tokens,**kwargs:tokens.text)
        def __call__(self,payload,seed):
            seen_payloads.append(dict(payload))
            result=self.model.generate(input_ids=SimpleNamespace(shape=(1,1)),max_new_tokens=256)
            return world.parse_response(result.text)
    wrapped=RetryingModel(Local(),world);wrapped.output=tmp_path
    assert wrapped({'actor':0},41)==valid and limits==[256,512]
    assert gpu.generate is generate
    records=[json.loads(x) for x in (tmp_path/'generation-attempts.jsonl').read_text().splitlines()]
    assert records[0]['status']=='invalid' and records[0]['raw']=='{"utterance":'
    assert records[1]['status']=='valid'
    assert 'response_format_requirement' not in seen_payloads[0]
    assert 'response_format_requirement' in seen_payloads[1]
    assert records[1]['prompt_variant']=='schema_reminder'
    malformed='{"utterance":"네, 늦은 사람을 먼저 알려주는 게 맞아.": "yes", 0.8, 0.7}'
    with pytest.raises(ValueError):extract_response(malformed,world)
    # A saved failed original must go directly to the corrective generation.
    import hashlib
    payload={'actor':2};row={**records[0],'raw':malformed,'seed':42,
        'payload_sha256':hashlib.sha256(world.canonical(payload).encode()).hexdigest()}
    with (tmp_path/'generation-attempts.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    limits.clear();seen_payloads.clear()
    assert wrapped(payload,42)==valid and limits==[512]
    assert 'response_format_requirement' in seen_payloads[0]


def test_resident_reports_generation_error_without_generic_disconnect():
    import io
    from types import SimpleNamespace
    from scripts.review_upgrade.world_resident import serve
    def fail(*args):raise ValueError('invalid JSON')
    output=io.StringIO()
    serve(io.StringIO(json.dumps({'config':{},'output':'unused'})+'\n'),output,SimpleNamespace(run_world=fail),object(),'hash')
    report=json.loads(output.getvalue())
    assert report['status']=='error' and report['message']=='invalid JSON'


def test_split_json_response_is_lossless_and_rejects_ambiguity(tmp_path):
    import hashlib
    from types import SimpleNamespace
    from scripts.review_upgrade import world
    from scripts.review_upgrade.world_resident import extract_response,RetryingModel
    raw='{"utterance":"네, 먼저 알려주세요."}\n{"acceptance":1}\n{"expected_others":0.85}'
    expected={'utterance':'네, 먼저 알려주세요.','acceptance':1,'expected_others':.85}
    assert extract_response(raw,world)==expected
    for invalid in (raw+'\n{"acceptance":0}',raw+' trailing',raw.replace('"acceptance":1','"acceptance":2'),'{"utterance":"hi"}\n{"acceptance":1}',raw+'\n{"extra":1}'):
        with pytest.raises(ValueError):extract_response(invalid,world)
    payload={'actor':4};seed=41000040
    record={'payload_sha256':hashlib.sha256(world.canonical(payload).encode()).hexdigest(),'seed':seed,'raw':raw,'tokens':100,'max_new_tokens':256,'status':'invalid'}
    log=tmp_path/'generation-attempts.jsonl';log.write_text(json.dumps(record)+'\n')
    wrapped=RetryingModel(SimpleNamespace(),world);wrapped.output=tmp_path
    assert wrapped(payload,seed)==expected
    records=[json.loads(x) for x in log.read_text().splitlines()]
    assert records[0]==record and records[-1]['status']=='recovered_cached'


def test_schema_constrained_fallback_is_applied_and_logged(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from scripts.review_upgrade import world,world_resident as worker
    valid={'utterance':'확인해 주세요.','acceptance':.6,'expected_others':.7}
    bad='{"acceptance":0.6,"expected_others":0.7,"utterance:"확인해 주세요."}'
    callback=object();calls=[]
    monkeypatch.setattr(worker,'json_constraint',lambda _:callback)
    class Result:
        def __init__(self,text):self.text=text
        def __getitem__(self,key):return SimpleNamespace(text=self.text,shape=(10,))
    def generate(**kwargs):
        calls.append(kwargs)
        return Result(json.dumps(valid) if kwargs.get('logits_processor')==[callback] else bad)
    class Local:
        model=SimpleNamespace(generate=generate)
        tokenizer=SimpleNamespace(decode=lambda tokens,**kwargs:tokens.text)
        def __call__(self,payload,seed):
            result=self.model.generate(input_ids=SimpleNamespace(shape=(1,1)))
            return world.parse_response(result.text)
    wrapped=worker.RetryingModel(Local(),world);wrapped.output=tmp_path
    assert wrapped({'actor':7},43)==valid
    assert len(calls)==3 and calls[-1]['logits_processor']==[callback]
    assert calls[-1]['max_new_tokens']==1024
    record=json.loads((tmp_path/'generation-attempts.jsonl').read_text().splitlines()[-1])
    assert record['constrained_json'] and record['generator_revision']==4


def test_preflight_rejects_wrong_provider_before_expense(tmp_path,monkeypatch):
    from scripts.review_upgrade import preflight
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(preflight.shutil,'which',lambda _: '/bin/true')
    monkeypatch.setattr(preflight.launch,'previous_cost',lambda _:0)
    monkeypatch.setattr(preflight.full_study,'existing_backup',lambda *args:tmp_path)
    monkeypatch.setenv('NGE_API_KEY','test')
    monkeypatch.setenv('NGE_BASE_URL','https://example.com/v1')
    with pytest.raises(RuntimeError,match='OpenRouter API key or base URL'):preflight.check()
