import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from normgenesis.core import (load_config, initialize, schedule, actor_payload, update_state,
                              run, events, validate_turn)
from normgenesis.evaluation import export_dataset, paired_report, probes

ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def config(self, folder, **changes):
        c = json.loads((ROOT / 'configs/smoke.json').read_text())
        c['countries'] = [str(ROOT / 'configs' / x) for x in c['countries']]
        c.update(changes)
        p = Path(folder) / 'config.json'
        p.write_text(json.dumps(c))
        return p

    def test_resume_exact_and_export_no_private_or_future(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self.config(tmp)
            out = Path(tmp) / 'run'
            run(config, out)
            first = events(out)
            run(config, out)
            self.assertEqual(first, events(out))
            dest = Path(tmp) / 'train.jsonl'
            with self.assertRaises(ValueError):
                export_dataset(out, dest)
            export_dataset(out, dest, allow_mock=True)
            rows = [json.loads(x) for x in dest.read_text().splitlines()]
            public = json.loads(rows[0]['messages'][1]['content'])
            self.assertEqual(public['conversation'], [])
            self.assertNotIn('belief', dest.read_text())
            self.assertNotIn('source_refs', dest.read_text())
            self.assertTrue(all(r['synthetic_fixture'] for r in rows))
            with self.assertRaises(FileExistsError):
                export_dataset(out, dest, allow_mock=True)

    def test_private_state(self):
        c = load_config(ROOT / 'configs/smoke.json')
        states = initialize(c)
        event = schedule(c, states)[0]
        a, b = event['participants']
        states[b]['memory'] = ['PRIVATE_SECRET']
        p = actor_payload(event, a, states, [], c)
        self.assertNotIn('PRIVATE_SECRET', json.dumps(p))
        self.assertEqual(p['self']['id'], a)

    def test_no_update_no_interaction_and_static(self):
        for condition in ('no_update', 'static', 'no_interaction'):
            with self.subTest(condition=condition), tempfile.TemporaryDirectory() as tmp:
                config = self.config(tmp, condition=condition)
                out = Path(tmp) / 'run'
                run(config, out)
                for e in events(out):
                    self.assertEqual(e['transitions'], [])
                    for a in e['participants']:
                        self.assertEqual(e['before'][a]['beliefs'], e['after'][a]['beliefs'])
                    if condition == 'no_interaction':
                        self.assertEqual(e['before'], e['after'])
                        self.assertEqual(e['turns'], [])

    def test_bad_evidence_and_nan_rejected(self):
        state = next(iter(initialize(load_config(ROOT / 'configs/smoke.json')).values()))
        scope = next(iter(state['beliefs']))
        proposal = {'belief': .9, 'scope': scope, 'evidence_ids':['unobserved'], 'interpretation':'x'}
        with self.assertRaises(ValueError):
            update_state(copy.deepcopy(state), proposal, [], scope, .5)
        proposal.update(belief=float('nan'), evidence_ids=[])
        with self.assertRaises(ValueError):
            update_state(state, proposal, [], scope, .5)
        with self.assertRaises(ValueError):
            validate_turn({'utterance':' ', 'action':'ask', 'end':False})

    def test_update_payload_excludes_self_evidence(self):
        from normgenesis.backend import Backend
        actual = Backend.mock
        def inspect(kind, payload):
            if kind == 'update':
                allowed = payload['allowed_evidence_ids']
                self.assertTrue(allowed)
                self.assertEqual(allowed, [t['id'] for t in payload['turns']
                                          if t['speaker'] != payload['self']['id']])
            return actual(kind, payload)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Backend, 'mock', side_effect=inspect):
                run(self.config(tmp, rounds=1), Path(tmp)/'run')

    def test_semantic_repair_is_bounded_and_preserves_failure(self):
        from normgenesis.core import checked_call, validate_turn
        class Fake:
            def __init__(self, repair): self.calls=[]; self.repair=repair
            def call(self, kind, payload, instruction):
                self.calls.append((kind, payload))
                return {'utterance':'', 'action':'ask', 'end':False} if kind=='turn' else self.repair
        good={'utterance':'hello','action':'ask','end':False}
        backend=Fake(good)
        result,_=checked_call(backend,'turn',{},'test',validate_turn)
        self.assertEqual(result,good)
        self.assertEqual([x[0] for x in backend.calls],['turn','turn_repair'])
        self.assertEqual(backend.calls[1][1]['invalid_response']['utterance'],'')
        bad=Fake({'utterance':'','action':'ask','end':False})
        with self.assertRaises(ValueError): checked_call(bad,'turn',{},'test',validate_turn)
        self.assertEqual(len(bad.calls),2)

    def test_malformed_json_can_be_repaired_once_without_masking_other_errors(self):
        from normgenesis.core import checked_call, validate_turn
        class Fake:
            def __init__(self, message): self.message=message;self.kinds=[]
            def call(self,kind,payload,instruction):
                self.kinds.append(kind)
                if kind=='turn': raise ValueError(self.message)
                return {'utterance':'hello','action':'ask','end':False}
        invalid=Fake('Model did not return a JSON object; raw response saved, event not committed')
        result,_=checked_call(invalid,'turn',{},'test',validate_turn)
        self.assertEqual(result['utterance'],'hello')
        self.assertEqual(invalid.kinds,['turn','turn_repair'])
        budget=Fake('Request exceeds paid input/output limits')
        with self.assertRaises(ValueError): checked_call(budget,'turn',{},'test',validate_turn)
        self.assertEqual(budget.kinds,['turn'])

    def test_initialization_pairing_and_new_country(self):
        c = load_config(ROOT / 'configs/smoke.json')
        a = initialize(c)
        c['condition'] = 'no_update'
        self.assertEqual(a, initialize(c))
        self.assertEqual(schedule(c, a), schedule(c, a))
        extra = copy.deepcopy(c['packs'][0])
        extra['country'] = 'NEW'
        c['packs'].append(extra)
        states = initialize(c)
        self.assertTrue(any(e['country'] == 'NEW' for e in schedule(c, states)))

    def test_fail_closed_and_resume_mid_event(self):
        from normgenesis.backend import Backend
        actual = Backend.mock
        calls = 0
        def failing(kind, payload):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError('simulated disconnect')
            return actual(kind, payload)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self.config(tmp)
            out = Path(tmp) / 'run'
            with patch.object(Backend, 'mock', side_effect=failing):
                with self.assertRaises(RuntimeError):
                    run(cfg, out)
            self.assertEqual(events(out), [])
            run(cfg, out)
            other = Path(tmp) / 'clean'
            run(cfg, other)
            self.assertEqual(events(out), events(other))

    def test_api_fixture_gate_and_config_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self.config(tmp, backend='api')
            with self.assertRaises(ValueError):
                load_config(cfg)
            cfg = self.config(tmp)
            out = Path(tmp) / 'run'
            run(cfg, out)
            cfg = self.config(tmp, seed=100)
            with self.assertRaises(ValueError):
                run(cfg, out)

    def test_probes_and_cluster_statistic(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self.config(tmp, rounds=1, encounters_per_round=1)
            out = Path(tmp) / 'run'
            run(cfg, out)
            result = probes(out, Path(tmp) / 'probes.jsonl', allow_mock=True)
            self.assertEqual(result['probes'], 3*2*4)
            p = Path(tmp) / 'ratings.csv'
            p.write_text('item_id,country,cluster_id,score\na,KR,f1,1\nb,KR,f2,0\nc,US,f3,0.5\n')
            r = paired_report(p)
            self.assertEqual(r['win_rate'], .5)
            self.assertTrue(r['ci95'][0] <= .5 <= r['ci95'][1])
            self.assertEqual(r, paired_report(p))


if __name__ == '__main__':
    unittest.main()
