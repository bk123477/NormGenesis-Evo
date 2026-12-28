"""Make a context-free next-turn view to compare sources with compatible inputs."""
import argparse
import json
from pathlib import Path
from scripts.prepare_baseline import transform


def prepare(source,destination):
    rows=[json.loads(x) for x in Path(source).read_text().splitlines() if x.strip()]
    result=[]
    for row in rows:
        converted=transform(row)
        if converted is not None:
            converted['view']='context_free'
            result.append(converted)
    if not result:raise ValueError('No usable next-turn examples')
    with Path(destination).open('x') as f:
        for row in result:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    return {'source_examples':len(rows),'usable_examples':len(result),'excluded':len(rows)-len(result),
            'warning':'Context-free diagnostic only; does not test longitudinal history.'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('destination');a=p.parse_args()
    print(json.dumps(prepare(a.source,a.destination)))
