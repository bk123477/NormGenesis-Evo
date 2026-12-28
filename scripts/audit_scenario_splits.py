"""Record lexical similarity between same-country scenarios in different splits."""
import argparse
import hashlib
import json
from pathlib import Path
from scripts.audit_overlap import shingles


def audit(rows, threshold=.3):
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Scenario IDs must be nonempty and unique')
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold must be between zero and one')
    scores=[]
    for index, first in enumerate(rows):
        for second in rows[index+1:]:
            if first['country'] != second['country'] or first['split'] == second['split']:
                continue
            a,b=shingles(first['context']),shingles(second['context'])
            score=len(a & b)/len(a | b) if a | b else 0
            scores.append({'first':first['id'],'second':second['id'],'jaccard':score})
    scores.sort(key=lambda x:x['jaccard'],reverse=True)
    return {'pairs_examined':len(scores),'threshold':threshold,
            'pairs_at_or_above_threshold':sum(x['jaccard']>=threshold for x in scores),
            'highest_pairs':scores[:20],
            'limitation':'Same-country context strings only; character overlap cannot rule out semantic, cross-language, or corpus contamination.'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scenarios');p.add_argument('output');a=p.parse_args()
    source=Path(a.scenarios);rows=[json.loads(x) for x in source.read_text().splitlines() if x.strip()]
    report=audit(rows);report['source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    with Path(a.output).open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:report[k] for k in ('pairs_examined','threshold','pairs_at_or_above_threshold','source_sha256')}))
