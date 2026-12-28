"""Unblind AI judge votes only after scoring; exclude order disagreements."""
import argparse
import csv
import json
from pathlib import Path
from scripts.human_packet import read_index
from normgenesis.evaluation import paired_report


def score(packet,judgments,out):
    key=read_index(Path(packet)/'private/key.jsonl')
    rows=[json.loads(x) for x in Path(judgments).read_text().splitlines() if x.strip()]
    pairs={};judges=set()
    for r in rows:
        item=r['item_id'];judge=r['judge'];swap=r['swapped'];choice=r['choice_original_order']
        if item not in key or not isinstance(judge,str) or not judge or type(swap) is not bool or choice not in ('A','B','tie','unrateable'):
            raise ValueError('Invalid judgment')
        pair=pairs.setdefault((item,judge),{})
        if swap in pair:raise ValueError('Duplicate judgment')
        pair[swap]=choice;judges.add(judge)
    if len(judges)!=2:raise ValueError('Exactly two judge models required')
    for judge in judges:
        if {item for item,j in pairs if j==judge}!=set(key):raise ValueError('Missing items for judge')
    out=Path(out);out.mkdir(parents=True,exist_ok=False);result={}
    for i,judge in enumerate(sorted(judges),1):
        output=[];excluded={'order_disagreement':0,'unrateable':0}
        for item,entry in sorted(key.items()):
            vote=pairs[item,judge]
            if set(vote)!={False,True}:raise ValueError('Missing order-swapped vote')
            if vote[False]!=vote[True]:excluded['order_disagreement']+=1;continue
            choice=vote[False]
            if choice=='unrateable':excluded['unrateable']+=1;continue
            if entry['full_side'] not in {'A','B'}:raise ValueError('Invalid private side')
            output.append({'item_id':entry['source_item_id'],'country':entry['country'],'cluster_id':entry['cluster_id'],
                           'score':.5 if choice=='tie' else int(choice==entry['full_side'])})
        path=out/f'judge-{i}.csv'
        with path.open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['item_id','country','cluster_id','score']);writer.writeheader();writer.writerows(output)
        result[judge]={'included':len(output),'excluded':excluded,'estimate':paired_report(path) if output else None}
    report={'judges':result,'warning':'AI-judged pairwise preference, not human data or normative truth. Conditional on order consistency; inspect exclusions and small-cluster uncertainty.'}
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet',required=True);p.add_argument('--judgments',required=True);p.add_argument('--output',required=True);a=p.parse_args();score(a.packet,a.judgments,a.output)
