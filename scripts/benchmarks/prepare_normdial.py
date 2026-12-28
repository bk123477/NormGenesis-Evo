"""Strip NormDial's turn labels and rationales for a next-utterance baseline."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import re

LABEL=re.compile(r'(?i)\s*:?\s*(adhered|violated|not relevant)\s*$')
SPEAKER=re.compile(r'^([^:：\n]{1,40})[:：]\s*(.+)$')
SYSTEM='Continue naturally as the specified speaker. Preserve legitimate disagreement; do not invent demographic stereotypes.'


def parse(text):
    if not isinstance(text,str) or not text.strip():return None,'empty'
    turns=[]
    for line in text.splitlines():
        line=line.strip()
        if not line:continue
        if '|' not in line:
            # Before the first labeled turn, header and actor metadata are not dialogue.
            if not turns:continue
            return None,'unlabeled_line'
        left=line.split('|',1)[0].strip();match=LABEL.search(left)
        if not match:return None,'unknown_label'
        speech=left[:match.start()].strip().rstrip(':：').strip()
        if speech.startswith(('(', '（')) and speech.endswith((')', '）')):speech=speech[1:-1].strip()
        m=SPEAKER.fullmatch(speech)
        if not m:return None,'unparsed_speaker'
        person,utterance=m.groups()
        if not person.strip() or not utterance.strip():return None,'empty_turn'
        turns.append({'speaker':person.strip(),'utterance':utterance.strip()})
    if len(turns)<2:return None,'too_short'
    if len({t['speaker'] for t in turns})>4:return None,'too_many_speakers'
    return turns,None


def prepare(root,destination):
    root=Path(root);manifest=json.loads((root/'manifest.json').read_text());counts=Counter();examples=[]
    files=manifest['files']
    if len(files)!=40:raise ValueError('Expected all 40 official CSVs')
    for meta in files:
        path=root/meta['path']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['sha256']:raise ValueError(f'File hash mismatch: {path}')
        parts=Path(meta['path']).parts;country={'American':'US','Chinese':'CN'}[parts[1]];kind=parts[2];category=parts[3]
        with path.open(encoding='utf-8-sig',newline='') as f:
            for index,row in enumerate(csv.DictReader(f)):
                source_id=f"{meta['path']}:{index}";turns,reason=parse(row.get('Labeled_Dialogue'))
                counts[f'{country}:{kind}:{reason or "accepted"}']+=1
                if reason:continue
                for i,t in enumerate(turns[1:],1):
                    public={'context':'','relationship':'','history':[],'speaker':t['speaker'],'conversation':turns[:i]}
                    examples.append({'id':f'{source_id}:t{i}','source_id':source_id,'source_revision':manifest['revision'],
                        'country':country,'source_category':category,'split':'train','family':None,
                        'condition':'released_normdial','synthetic_fixture':False,'review_status':'pending',
                        'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(public,ensure_ascii=False)},
                                    {'role':'assistant','content':t['utterance']}]})
    dest=Path(destination);dest.mkdir(parents=True,exist_ok=False)
    (dest/'candidates.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in examples))
    report={'revision':manifest['revision'],'examples':len(examples),'counts':dict(counts),
            'status':'pending_review_not_training_ready','languages':['en','zh'],
            'limits':'Norm labels, rationales and situation summaries are omitted. Parser exclusions and source rights need review; no Korean; no independent train/test split has been established.'}
    (dest/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('destination');a=p.parse_args();prepare(a.root,a.destination)
