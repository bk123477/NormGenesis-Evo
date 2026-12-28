"""Check family and lexical overlap before training on simulated worlds."""
import argparse
from difflib import SequenceMatcher
import json
import re
import unicodedata
from pathlib import Path
from scripts.cloud.backup import verify,sha


def normalize(text):return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',text).casefold()).strip()


def audit(paths,threshold=.85):
    if not 0<threshold<=1:raise ValueError('Threshold must be in (0,1]')
    worlds=[];families={};topics={}
    for path in paths:
        root=Path(path);verify(root);s=json.loads((root/'summary.json').read_text())
        if s.get('split') not in {'train','dev','test'} or not s.get('family_id') or s['family_id']=='unspecified':
            raise ValueError('Each world requires an explicit train/dev/test split and family')
        key=(s['country'],s['family_id']);old=families.setdefault(key,s['split'])
        if old!=s['split']:raise ValueError(f'Family crosses splits: {key}')
        topic=normalize(s['topic'])
        if key in topics and topics[key]!=topic:raise ValueError(f'Inconsistent topic within family: {key}')
        topics[key]=topic
        worlds.append({'path':str(root.resolve()),'manifest_sha256':sha(root/'backup-manifest.json'),'country':s['country'],'family':s['family_id'],
                       'split':s['split'],'topic':s['topic']})
    if not any(w['split']=='train' for w in worlds) or not any(w['split']=='test' for w in worlds):
        raise ValueError('Both train and test worlds are required')
    unique={}
    for w in worlds:unique[(w['country'],w['family'],w['split'])]=w
    families_list=list(unique.values());exact=[];near=[]
    for i,a in enumerate(families_list):
        for b in families_list[i+1:]:
            if a['split']==b['split']:continue
            ta,tb=normalize(a['topic']),normalize(b['topic']);similarity=SequenceMatcher(None,ta,tb).ratio()
            row={'left':a['family'],'right':b['family'],'countries':[a['country'],b['country']],'similarity':similarity}
            if ta==tb:exact.append(row)
            elif a['country']==b['country'] and similarity>=threshold:near.append(row)
    return {'worlds':len(worlds),'sources':worlds,'families':len(unique),'exact_cross_split_topics':exact,'near_cross_split_topics':near,
            'threshold':threshold,'pass_exact':not exact,
            'warning':'Lexical check cannot establish semantic independence, paraphrase or translation disjointness; review separately.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worlds',nargs='+',required=True);p.add_argument('--output',required=True);p.add_argument('--threshold',type=float,default=.85);a=p.parse_args()
    result=audit(a.worlds,a.threshold)
    with Path(a.output).open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result))
    if not result['pass_exact']:raise SystemExit('Exact cross-split overlap detected; do not train')
