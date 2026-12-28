"""Report whether lexical retrieval selected the AI-authored oracle segment."""
import json
import uuid
from collections import defaultdict
from pathlib import Path
from scripts.cloud.backup import verify
from scripts.cloud.run import sha
from scripts.review_upgrade.world_infer import read_index,retrieve


def analyze(evaluations,contexts):
    cases=read_index(contexts);result=[]
    for root in map(Path,evaluations):
        verify(root);done=json.loads((root/'complete.json').read_text())
        for variant in ('full-retrieved-history','base-retrieved-history'):
            folder=root/variant
            if not folder.exists():continue
            meta=json.loads((folder/'manifest.json').read_text())
            pred=read_index(folder/'predictions.jsonl')
            if meta['contexts_sha256']!=sha(contexts) or meta['input_view']!='retrieved_history' or pred.keys()!=cases.keys():raise ValueError('Retrieval provenance mismatch')
            grouped=defaultdict(list)
            for item,r in pred.items():
                value=r.get('retrieved_matches_ai_oracle')
                expected=retrieve(cases[item]['history_segments'],cases[item]['current'])==cases[item]['relevant_history']
                if type(value) is not bool or value!=expected:raise ValueError('Retrieval selection mismatch')
                grouped[cases[item]['country']].append(int(value))
            result.append({'model':done['model'],'seed':done['seed'],'variant':variant,
                           'by_country':{k:{'correct':sum(v),'items':len(v),'rate':sum(v)/len(v)} for k,v in grouped.items()}})
    if not result:raise ValueError('No retrieval predictions')
    return {'results':result,'warning':'Agreement with AI-authored oracle segment, not human relevance or semantic retrieval quality; translated items are correlated.'}


def prepare(evaluations,contexts,output):
    out=Path(output)
    provenance={'contexts_sha256':sha(contexts),'code_sha256':sha(__file__),
                'evaluation_backups':{str(p):sha(Path(p)/'backup-manifest.json') for p in evaluations}}
    if out.exists():
        verify(out)
        if json.loads((out/'inputs.json').read_text())!=provenance:raise ValueError('Retrieval audit inputs changed; select a new output')
        return
    from scripts.cloud import backup
    report=analyze(evaluations,contexts)
    temp=out.with_name(out.name+'.incomplete.'+uuid.uuid4().hex);temp.mkdir(parents=True,mode=0o700)
    (temp/'inputs.json').write_text(json.dumps(provenance,indent=2)+'\n')
    (temp/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    backup.create(temp);verify(temp);temp.rename(out)
    print(f'검색 진단 백업 검증: {out}',flush=True)
