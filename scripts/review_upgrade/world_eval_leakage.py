"""Exact overlap diagnostic between generated training targets and AI test inputs."""
import hashlib
import json
import re
import unicodedata
from pathlib import Path


def normalize(text):return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',text).casefold()).strip()


def audit(dataset_paths,contexts):
    cases=[json.loads(x) for x in Path(contexts).read_text().splitlines() if x.strip()]
    if not cases:raise ValueError('Empty evaluation cases')
    tests={}
    for case in cases:
        if case.get('split')!='test':raise ValueError('Non-test case in AI evaluation')
        fields=[('history',case.get('history')),('current',case.get('current'))]
        if 'relevant_history' in case:fields.append(('relevant_history',case['relevant_history']))
        if 'history_segments' in case:
            if not isinstance(case['history_segments'],list):raise ValueError('Invalid history segments')
            fields.extend((f'history_segments[{i}]',s) for i,s in enumerate(case['history_segments']))
        for field,value in fields:
            if not isinstance(value,str) or not value.strip():raise ValueError('Missing AI test content')
            tests.setdefault(normalize(value),[]).append({'item_id':case['item_id'],'field':field})
    matches=[];counts={}
    for path in map(Path,dataset_paths):
        name=f'{path.parent.name}/{path.name}'
        n=0
        for line in path.read_text().splitlines():
            if not line.strip():continue
            row=json.loads(line);n+=1
            target=row['messages'][-1]['content']
            if not isinstance(target,str) or not target.strip():raise ValueError('Empty training target')
            if normalize(target) in tests:
                matches.append({'dataset':name,'training_id':row['id'],'evaluation_fields':tests[normalize(target)]})
        counts[name]=n
    return {'dataset_examples':counts,'evaluation_items':len(cases),'exact_matches':matches,'pass_exact':not matches,
            'evaluation_sha256':hashlib.sha256(Path(contexts).read_bytes()).hexdigest(),
            'warning':'Exact target-to-input match only; semantic, translated and source-pretraining contamination are not excluded.'}
