import json
from pathlib import Path

import pytest

from scripts.validity.probe_packets import BRANCHES, build_rows, sample_jobs


def test_sampling_is_balanced_and_reproducible():
    jobs = [{'split': 'test', 'condition': 'evo', 'country': c, 'family': f'{c}-{i}', 'model_index': m}
            for c in ('US', 'CN', 'KR') for i in range(3) for m in (1, 2)]
    selected, families = sample_jobs(jobs, 2, 42)
    assert (selected, families) == sample_jobs(jobs, 2, 42)
    assert len(selected) == 12 and all(len(v) == 2 for v in families.values())
    with pytest.raises(ValueError):
        sample_jobs(jobs[:-1], 2, 42)


def test_probe_export_omits_private_state_and_rejects_mismatch(tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'run.sqlite').write_bytes(b'db')
    job = {'family': 'f', 'model_index': 1, 'country': 'KR', 'output': str(run)}
    events = []
    rows = []
    for i in range(2):
        event = {'id': f'e{i}', 'country': 'KR', 'synthetic_fixture': False,
                 'participants': ['a', 'b'], 'scenario': {'family': 'f', 'context': 'situation', 'relationship': 'friends'},
                 'before': {a: {'memory': [], 'private': 'SECRET'} for a in ('a', 'b')},
                 'turns': [{'speaker': 'a', 'utterance': 'hello', 'private': 'SECRET'}]}
        events.append(event)
        for actor in event['participants']:
            for branch in BRANCHES:
                rows.append({'id': f'e{i}:{actor}:{branch}', 'country': 'KR', 'family': 'f',
                             'branch': branch, 'response': branch, 'context': 'followup', 'synthetic_fixture': False})
    probe = tmp_path / 'f-model1.jsonl'
    probe.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    contexts, responses, _ = build_rows([job], tmp_path, loader=lambda _: events)
    assert len(contexts) == 4 and all(len(v) == 4 for v in responses.values())
    assert 'SECRET' not in json.dumps(contexts)
    rows[0]['context'] = 'different'
    probe.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with pytest.raises(ValueError, match='contexts differ'):
        build_rows([job], tmp_path, loader=lambda _: events)
