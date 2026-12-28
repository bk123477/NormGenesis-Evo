"""Prospective resource and normal-approximation precision calculation; no empirical results."""
import argparse
import json
import math
from statistics import NormalDist
from pathlib import Path


def estimate(c):
    n_countries = len(c['countries'])
    n = n_countries * c['independent_families_per_country']
    if n < 2 or c['daily_free_calls'] <= 0:
        raise ValueError('At least two independent families and positive daily quota required')
    per_condition = {}
    for condition in c['conditions']:
        updates = 0 if condition in {'static', 'no_update'} else c['updates_per_encounter']
        per_condition[condition] = n*c['generator_families']*c['encounters_per_family']*(
            c['max_turns']+updates+c['judges_per_encounter'])
    probes = n*c['generator_families']*c['encounters_per_family']*c['participants_per_encounter']*c['probe_branches']
    norm = NormalDist()
    critical = norm.inv_cdf(1-c['alpha_two_sided']/2)
    effect = c['minimum_win_rate_gain']/c['family_win_rate_sd_assumption']
    shift = effect*math.sqrt(n)
    power = 1-norm.cdf(critical-shift)+norm.cdf(-critical-shift)
    needed = math.ceil(((critical+norm.inv_cdf(c['target_power']))/effect)**2)
    calls = sum(per_condition.values())+probes
    return dict(independent_families=n, calls_by_condition=per_condition,
                full_condition_probe_calls=probes, planned_max_calls=calls,
                quota_days_at_max_calls=math.ceil(calls/c['daily_free_calls']),
                assumed_normal_power=power, approximate_required_families=needed,
                assumptions='Independent country-specific families, equal allocation, SD known; normal approximation only. Generator replications are not extra independent families. Not measured power.',
                excluded='Training corpus, extra probe conditions, API evaluators, failures, health checks, human annotation and local training.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('config')
    args = p.parse_args()
    print(json.dumps(estimate(json.loads(Path(args.config).read_text())), indent=2))
