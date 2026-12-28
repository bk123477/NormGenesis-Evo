"""Create a blinded paired-response packet; retain provenance outside evaluator files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random


def read_index(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ids = [r['item_id'] for r in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Empty input or duplicate item IDs')
    return {r['item_id']: r for r in rows}


def packet(contexts, full, comparator, destination, seed=42, allow_mock=False, clusters=None):
    sources = [Path(contexts), Path(full), Path(comparator)]
    context, left, right = [read_index(p) for p in sources]
    if not context.keys() == left.keys() == right.keys():
        raise ValueError('Context and both response sets must have exactly matching IDs')
    cluster_rows = read_index(clusters) if clusters else None
    if cluster_rows is not None:
        if context.keys() != cluster_rows.keys() or any(not isinstance(r.get('norm_id'),str) or not r['norm_id'] for r in cluster_rows.values()):
            raise ValueError('Cluster IDs must match all contexts')
        sources.append(Path(clusters))
    ids = sorted(context)
    for item in ids:
        c = context[item]
        if c.get('split') != 'test' or (c.get('synthetic_fixture', True) and not allow_mock):
            raise ValueError('Non-fixture test contexts required')
        if not isinstance(c.get('public_context'), str) or not c['public_context'].strip():
            raise ValueError('Explicit evaluator-facing public_context is required')
        if not c.get('country') or not c.get('cluster_id'):
            raise ValueError('Country and independent cluster required')
        for response in (left[item], right[item]):
            if any(response.get(k) != c[k] for k in ('country', 'cluster_id')):
                raise ValueError('Response country/cluster mismatch')
            if not isinstance(response.get('response'), str) or not response['response'].strip():
                raise ValueError('Empty response')
    rng = random.Random(seed)
    rng.shuffle(ids)
    public, private = [], []
    for index, item in enumerate(ids):
        full_side = rng.choice(['A', 'B'])
        c = context[item]
        blind = f'E{index+1:06d}'
        public.append({'item_id':blind, 'country':c['country'], 'context':c['public_context'],
                       'candidate_A':left[item]['response'] if full_side == 'A' else right[item]['response'],
                       'candidate_B':right[item]['response'] if full_side == 'A' else left[item]['response']})
        private.append({'item_id':blind, 'source_item_id':item, 'country':c['country'],
                        'cluster_id':cluster_rows[item]['norm_id'] if cluster_rows else c['cluster_id'], 'full_side':full_side})
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    secret = dest/'private'
    secret.mkdir(mode=0o700)
    for path, rows in [(dest/'items.jsonl', public), (secret/'key.jsonl', private)]:
        with path.open('x') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False)+'\n')
    (secret/'key.jsonl').chmod(0o600)
    with (dest/'ratings.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['item_id','rater_id','choice','naturalness_A','naturalness_B','context_fit_A','context_fit_B','stereotype_A','stereotype_B','unrateable_reason'])
        for row in public:
            writer.writerow([row['item_id']]+['']*9)
    manifest = {'seed':seed, 'items':len(public), 'synthetic_fixture':any(context[i].get('synthetic_fixture', True) for i in ids),
                'sources':[{'path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources],
                'instruction':'Distribute only items.jsonl and a separate ratings.csv copy per evaluator. Never distribute private/.'}
    (secret/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return {'items':len(public), 'destination':str(dest), 'synthetic_fixture':manifest['synthetic_fixture']}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('contexts','full','comparator','destination'):
        p.add_argument(name)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--allow-mock', action='store_true')
    p.add_argument('--clusters', help='Optional private item_id/norm_id mapping for clustered analysis')
    a = p.parse_args()
    print(json.dumps(packet(a.contexts,a.full,a.comparator,a.destination,a.seed,a.allow_mock,a.clusters)))
