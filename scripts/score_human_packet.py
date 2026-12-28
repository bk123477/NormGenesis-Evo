"""Unblind completed human ratings with a prespecified plurality/tie rule."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from scripts.human_packet import read_index


def aggregate(key_path, rating_paths, destination, min_raters=3):
    if min_raters < 1:
        raise ValueError('min_raters must be positive')
    key = read_index(key_path)
    votes, seen = defaultdict(list), set()
    unrateable = 0
    for path in rating_paths:
        with Path(path).open(newline='') as f:
            for row in csv.DictReader(f):
                item, rater = row['item_id'], row['rater_id'].strip()
                if item not in key or not rater or (item, rater) in seen:
                    raise ValueError('Unknown item, missing rater, or duplicate rater/item')
                seen.add((item, rater))
                choice = row['choice'].strip()
                if choice not in {'A','B','tie','unrateable'}:
                    raise ValueError('choice must be A/B/tie/unrateable')
                if key[item]['full_side'] not in {'A', 'B'}:
                    raise ValueError('Invalid blinding key')
                if choice == 'unrateable':
                    if not row.get('unrateable_reason', '').strip():
                        raise ValueError('Unrateable requires a reason')
                    unrateable += 1
                    continue
                votes[item].append(.5 if choice == 'tie' else float(choice == key[item]['full_side']))
    output, excluded = [], []
    for item, info in key.items():
        if len(votes[item]) < min_raters:
            excluded.append(item)
            continue
        counts = Counter(votes[item])
        winners = [score for score, n in counts.items() if n == max(counts.values())]
        score = winners[0] if len(winners) == 1 else .5
        output.append({'item_id':info['source_item_id'], 'country':info['country'], 'cluster_id':info['cluster_id'], 'score':score})
    if not output:
        raise ValueError('No items have enough valid ratings; no report written')
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    with (dest/'paired_scores.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['item_id','country','cluster_id','score'])
        writer.writeheader()
        writer.writerows(output)
    report = {'included_items':len(output), 'expected_items':len(key), 'insufficient_raters':excluded,
              'unrateable_ratings':unrateable, 'minimum_valid_raters':min_raters,
              'rule':'plurality of full-win/comparator-win/tie; tied plurality becomes tie',
              'complete_coverage':not excluded}
    (dest/'aggregation.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('destination')
    p.add_argument('ratings', nargs='+')
    p.add_argument('--min-raters',type=int,default=3)
    a = p.parse_args()
    print(json.dumps(aggregate(a.key,a.ratings,a.destination,a.min_raters)))
