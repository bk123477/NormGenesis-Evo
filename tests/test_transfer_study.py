import csv
import json

import pytest

from scripts.transfer import study


def example():
    return [{'item_id':f'{h}-{s}','family_id':'f1','country':'KR','language':'ko',
             'author_id':'author','reviewer_id':'reviewer','history_type':h,'scope_type':s,
             'history':f'history {h}','current':f'context {s}',
             'human_authored':True,'independently_reviewed':True}
            for h,s in sorted(study.CELLS)]


def test_factorial_validation_and_crossed_controls():
    items=example();assert len(study.validate(items))==1
    with pytest.raises(ValueError,match='four cells'):study.validate(items[:-1])
    items[0]['current']='unmatched'
    with pytest.raises(ValueError,match='Current context'):study.validate(items)


def test_prepare_preserves_private_author_fields(tmp_path):
    source=tmp_path/'source';source.write_text(''.join(json.dumps(x)+'\n' for x in example()))
    out=tmp_path/'prepared';study.prepare(source,out)
    contexts=study.rows(out/'contexts.jsonl')
    assert len(contexts)==4 and 'author_id' not in contexts[0] and 'reviewer_id' not in contexts[0]
    with pytest.raises(FileExistsError):study.prepare(source,out)


def test_factorial_uses_complete_families_and_reports_interaction(tmp_path):
    source=tmp_path/'source';source.write_text(''.join(json.dumps(x)+'\n' for x in example()))
    paired=tmp_path/'paired.csv'
    with paired.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['item_id','country','cluster_id','score']);writer.writeheader()
        for r in example():writer.writerow({'item_id':r['item_id'],'country':'KR','cluster_id':'f1',
                                             'score':1 if r['item_id']=='negotiated-same' else .5})
    result=study.factorial(source,paired,repetitions=100)
    assert result['interaction']==.5 and result['families_by_country']=={'KR':1}


def test_packet_rejects_predictions_from_different_contexts(tmp_path):
    source=tmp_path/'source';source.write_text(''.join(json.dumps(x)+'\n' for x in example()))
    out=tmp_path/'prepared';study.prepare(source,out);context=out/'contexts.jsonl'
    files=[]
    for name in ('left','right'):
        directory=tmp_path/name;directory.mkdir();prediction=directory/'predictions.jsonl'
        prediction.write_text('')
        (directory/'manifest.json').write_text(json.dumps({'contexts_sha256':'wrong'}))
        files.append(prediction)
    with pytest.raises(ValueError,match='different contexts'):
        study.make_packet(context,*files,tmp_path/'packet',42)


def test_blind_packet_and_scoring_on_temporary_fixture(tmp_path):
    source=tmp_path/'source';source.write_text(''.join(json.dumps(x)+'\n' for x in example()))
    prepared=tmp_path/'prepared';study.prepare(source,prepared);context=prepared/'contexts.jsonl'
    predictions=[]
    for name in ('left','right'):
        folder=tmp_path/name;folder.mkdir();path=folder/'predictions.jsonl'
        path.write_text(''.join(json.dumps({'item_id':r['item_id'],'country':r['country'],
                         'cluster_id':r['cluster_id'],'response':name})+'\n' for r in study.rows(context)))
        (folder/'manifest.json').write_text(json.dumps({'contexts_sha256':study.sha(context),'base_manifest_sha256':'base'}))
        (folder/'complete.json').write_text(json.dumps({'predictions_sha256':study.sha(path)}))
        predictions.append(path)
    packet=tmp_path/'packet';study.make_packet(context,*predictions,packet,42)
    public=study.rows(packet/'items.jsonl');ratings=[]
    for rater in range(3):
        file=tmp_path/f'rater-{rater}.csv';ratings.append(file)
        with file.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['item_id','rater_id','choice']);writer.writeheader()
            for item in public:writer.writerow({'item_id':item['item_id'],'rater_id':str(rater),'choice':'tie'})
    output=tmp_path/'score';study.score(packet,ratings,output,3,42,source)
    assert json.loads((output/'cluster-summary.json').read_text())['win_rate']==.5
    assert json.loads((output/'factorial-summary.json').read_text())['interaction']==0
