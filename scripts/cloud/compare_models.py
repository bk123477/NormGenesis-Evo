"""Paired cross-model sensitivity analysis of completed, locally backed-up runs."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

from scripts.benchmarks.judge_losona import cluster_interval, read_index
from scripts.benchmarks.score_socialdial import classify


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified(path, relative, manifest):
    file = path / relative
    if manifest.get(relative) != sha(file):
        raise ValueError(f'Backup input changed or missing from manifest: {file}')
    return file


def effects(values, clusters, seed=42):
    """Compare within-model paired effects and their cross-model differences."""
    if len(values) < 2 or not clusters:
        raise ValueError('At least two models and one cluster are required')
    keys = set(clusters)
    if any(set(rows) != keys for rows in values.values()):
        raise ValueError('Models must share exactly the same test items')
    ordered = sorted(keys)

    def interval(rows):
        diffs = [rows[x] for x in ordered]
        ci, n = cluster_interval(diffs, [clusters[x] for x in ordered], seed=seed)
        return {'estimate':sum(diffs)/len(diffs), 'ci95':ci, 'items':len(diffs), 'clusters':n}

    individual = {name:interval(rows) for name, rows in values.items()}
    contrasts = {}
    for left, right in itertools.combinations(sorted(values), 2):
        contrasts[f'{left} vs {right}'] = interval({i:values[left][i]-values[right][i] for i in keys})
    return {'within_model':individual, 'difference_in_differences':contrasts, 'seed':seed}


def analyze(directories):
    social_gold_path = Path('outputs/pipeline-v1/socialdial-evalset/gold.jsonl')
    social_context = Path('outputs/pipeline-v1/socialdial-evalset/contexts.jsonl')
    gold = read_index(social_gold_path)
    clusters = {}
    for item,row in gold.items():
        source=row.get('source_dialogue_id')
        if not (type(source) is int or isinstance(source,str) and source.strip()):
            raise ValueError('SocialDial source dialogue ID must be an integer or nonempty string')
        clusters[item]=json.dumps(source,ensure_ascii=False)
    if len(set(clusters.values())) != len(clusters):
        raise ValueError('SocialDial requires one item per independent dialogue')
    names = ('evo', 'memory_only', 'evo_no_history')
    results = {name:{} for name in names[1:]}
    identities = {}
    for directory in map(Path, directories):
        manifest = json.loads((directory/'backup-manifest.json').read_text())['files']
        done = json.loads(verified(directory, 'complete.json', manifest).read_text())
        if done.get('status') != 'gpu_predictions_complete':
            raise ValueError(f'Incomplete GPU study: {directory}')
        if done.get('socialdial_gold_sha256') != sha(social_gold_path):
            raise ValueError('Current SocialDial gold differs from the GPU study input')
        model = done['model'] + '@' + done['revision']
        if model in identities:
            raise ValueError(f'Duplicate model revision: {model}')
        identities[model] = str(directory.resolve())
        predictions = {}
        for name in names:
            relative = f'predictions/{name}-socialdial.jsonl'
            path = verified(directory, relative, manifest)
            meta = json.loads(verified(directory, relative+'.manifest.json', manifest).read_text())
            if meta['input_sha256'] != sha(social_context):
                raise ValueError('Current SocialDial contexts differ from the prediction inputs')
            rows = read_index(path)
            if rows.keys() != gold.keys() or any(r.get('model') != name for r in rows.values()):
                raise ValueError('Prediction items or condition labels do not match')
            predictions[name] = {i:int(classify(r['response']) == gold[i]['label']) for i,r in rows.items()}
        for name in names[1:]:
            results[name][model] = {i:predictions['evo'][i]-predictions[name][i] for i in gold}
        original = json.loads(verified(directory, 'socialdial-summary.json', manifest).read_text())
        for name in names:
            observed = sum(predictions[name].values()) / len(gold)
            if abs(original['scores'][name]['accuracy'] - observed) > 1e-12:
                raise ValueError('Current SocialDial gold differs from the backed-up summary')
    return {'benchmark':'adapted SocialDial', 'gold_sha256':sha(social_gold_path),
            'contexts_sha256':sha(social_context), 'models':identities,
            'contrasts':{f'evo vs {name}':effects(rows,clusters) for name,rows in results.items()},
            'warning':'Exploratory Chinese classification, not human dialogue quality or a causal model-size effect. Independent unit: source dialogue.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directories', nargs='+')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = analyze(args.directories)
    with Path(args.output).open('x') as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write('\n')
    print(json.dumps({'output':args.output, 'models':len(result['models'])}))
