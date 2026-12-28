"""External validation utilities; these consume measured labels, not inferred ground truth."""
import csv
import json
import math
import statistics
from pathlib import Path
from .core import require


def js_divergence(human, agent):
    require(len(human) == len(agent) and len(human) >= 2, 'Aligned category counts required')
    for counts in (human, agent):
        require(all(type(x) in {int, float} and math.isfinite(x) and x >= 0 for x in counts)
                and sum(counts) > 0, 'Finite nonnegative counts with positive sum required')
    p = [x / sum(human) for x in human]
    q = [x / sum(agent) for x in agent]
    m = [(x+y)/2 for x, y in zip(p, q)]
    return sum(.5*x*math.log2(x/z) for dist in (p, q) for x, z in zip(dist, m) if x)


def grounding_report(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    require(bool(rows), 'No measured distributions')
    seen, cells = set(), []
    for r in rows:
        key = (r['country'], r['cell'], r['scope'])
        require(key not in seen, 'Duplicate cell/scope')
        require(r.get('split') == 'test' and r.get('synthetic_fixture') is False,
                'Held-out measured distributions required')
        seen.add(key)
        cells.append({'country':key[0], 'cell':key[1], 'scope':key[2],
                      'js_bits':js_divergence(r['human_counts'], r['agent_counts']),
                      'human_n':sum(r['human_counts']), 'agent_n':sum(r['agent_counts'])})
    return {'cells':cells, 'cell_scope_macro_js_bits':statistics.mean(c['js_bits'] for c in cells),
            'warning':'Descriptive only: no sampling CI or claim of population representativeness'}


def judge_report(path):
    groups, seen = {}, set()
    with Path(path).open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            require(r['item_id'] not in seen, 'Aggregate raters per item before agreement analysis')
            seen.add(r['item_id'])
            h, j = int(r['human']), int(r['judge'])
            require(1 <= h <= 5 and 1 <= j <= 5, 'Ratings must be 1..5')
            matrix = groups.setdefault((r['country'], r['cell']), [[0]*5 for _ in range(5)])
            matrix[h-1][j-1] += 1
    require(bool(groups), 'No paired ratings')
    result = []
    for (country, cell), m in groups.items():
        n = sum(map(sum, m))
        observed = sum(m[i][i] for i in range(5)) / n
        expected = sum(sum(m[i])*sum(row[i] for row in m) for i in range(5)) / n**2
        result.append({'country':country, 'cell':cell, 'n':n, 'exact_agreement':observed,
                       'cohen_kappa':(observed-expected)/(1-expected) if expected < 1 else None,
                       'mae':sum(abs(i-j)*m[i][j] for i in range(5) for j in range(5))/n,
                       'confusion_human_rows_judge_columns':m})
    return {'groups':result, 'warning':'Unweighted kappa on aggregated ordinal ratings; no automatic quality gate'}
