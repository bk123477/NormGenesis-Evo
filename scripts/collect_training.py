"""Collect complete training runs without mixing scenario families or future data."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
from normgenesis.evaluation import export_dataset
from normgenesis.core import events


def collect(study,output):
    study=Path(study);manifest=json.loads((study/'study-manifest.json').read_text())
    jobs=[j for j in manifest['jobs'] if j['split']=='train']
    if not jobs:raise ValueError('No train jobs')
    for job in jobs:
        if not (Path(job['output'])/'run.sqlite').exists():raise ValueError(f"Incomplete training run: {job['family']} {job['condition']}")
        e=events(job['output'])
        if len(e)!=2 or any(x['split']!='train' for x in e):raise ValueError(f"Incomplete or invalid events: {job['family']} {job['condition']}")
    dest=Path(output);dest.mkdir(parents=True,exist_ok=False);counts=Counter()
    with tempfile.TemporaryDirectory() as temp:
        for index,job in enumerate(jobs):
            views=['full','no_history'] if job['condition']=='evo' else ['full']
            for view in views:
                path=Path(temp)/f'{index}-{view}.jsonl'
                export_dataset(job['output'],path,view)
                target=dest/f"{job['condition']}.{view}.jsonl"
                with target.open('a',encoding='utf-8') as out:
                    for line in path.read_text().splitlines():
                        row=json.loads(line);row['id']=f"{job['family']}:model{job['model_index']}:{row['id']}"
                        row['generator_index']=job['model_index']
                        out.write(json.dumps(row,ensure_ascii=False)+'\n');counts[target.name]+=1
    report={'study':str(study.resolve()),'study_manifest_sha256':hashlib.sha256((study/'study-manifest.json').read_bytes()).hexdigest(),'training_jobs':len(jobs),'examples':dict(counts),
            'note':'Only completed train events exported; full/no-history targets have identical IDs. Not a benchmark result.'}
    (dest/'report.json').write_text(json.dumps(report,indent=2)+'\n');return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study');p.add_argument('output');a=p.parse_args();print(json.dumps(collect(a.study,a.output),indent=2))
