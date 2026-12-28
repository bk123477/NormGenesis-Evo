import threading
import time
import unittest
import urllib.error
import sqlite3
from unittest.mock import patch
from scripts import resilience


class ResilienceTests(unittest.TestCase):
    def test_only_no_evidence_float_rounding_is_normalized_and_audited(self):
        from normgenesis.core import update_state
        class Backend:
            config={'model':'fixture'}
            def __init__(self,result):self.result=result;self.db=sqlite3.connect(':memory:')
            def call(self,*args):return dict(self.result)
        payload={'belief':0.15000000000000002,'interpretation':'same','scope':'s','event_id':'e','self':{'id':'a'}}
        def state():return {'persona':{'id':'a'},'beliefs':{'s':payload['belief']},'interpretations':{'s':'same'}}
        def original(*args):raise ValueError('Unsupported change')
        candidate={'belief':0.15,'interpretation':'same','scope':'s','evidence_ids':[]}
        backend=Backend(candidate);current=state()
        corrected,transition=resilience.checked_call(original,backend,'update',payload,'',
            lambda r:update_state(current,r,[],'s',.5))
        self.assertEqual(corrected['belief'],payload['belief'])
        self.assertEqual(transition['old'],transition['new'])
        self.assertEqual(candidate['belief'],.15)
        self.assertEqual(backend.db.execute('select count(*) from recovery_audit').fetchone()[0],1)
        for changes in ({'belief':.16},{'interpretation':'changed'},{'scope':'other'},{'evidence_ids':['unknown']}):
            invalid=Backend({**candidate,**changes});current=state()
            with self.assertRaises(ValueError):resilience.checked_call(original,invalid,'update',payload,'',
                lambda r:update_state(current,r,[],'s',.5))
            self.assertEqual(current,state())
            self.assertIsNone(invalid.db.execute("select name from sqlite_master where name='recovery_audit'").fetchone())

    def test_invalid_repair_is_retried_without_changing_old_response(self):
        invalid={'outcome':'agreement'}
        class Backend:
            calls=[]
            def call(self,kind,payload,instruction):
                self.calls.append((kind,payload))
                return {'outcome':'negotiation'}
        def original(*args):raise ValueError('Invalid outcome')
        def validate(result):
            if result['outcome'] not in {'negotiation','unresolved'}:raise ValueError('Invalid outcome')
        backend=Backend()
        result,_=resilience.checked_call(original,backend,'judge',{'event':'example'},'instruction',validate)
        self.assertEqual(result['outcome'],'negotiation')
        self.assertEqual(invalid['outcome'],'agreement')
        self.assertEqual(backend.calls[0][0],'judge_validation_retry')
        self.assertIn('negotiation',backend.calls[0][1]['allowed_outcomes'])

    def test_exhausted_validation_is_bounded_and_unknown_errors_not_retried(self):
        class Backend:
            calls=0
            def call(self,*args):self.calls+=1;return {'outcome':'agreement'}
        def original(*args):raise ValueError('Invalid outcome')
        def validate(_):raise ValueError('Invalid outcome')
        backend=Backend()
        with self.assertRaisesRegex(ValueError,'retries exhausted'):
            resilience.checked_call(original,backend,'judge',{},'instruction',validate)
        self.assertEqual(backend.calls,3)
        with self.assertRaisesRegex(ValueError,'unexpected'):
            resilience.checked_call(lambda *args:(_ for _ in ()).throw(ValueError('unexpected')),backend,'judge',{},'',validate)
        self.assertEqual(backend.calls,3)

    def test_transient_retries_are_bounded_and_payment_errors_not_retried(self):
        self.assertFalse(resilience.transient(urllib.error.HTTPError('https://example',402,'x',{},None)))
        self.assertTrue(resilience.transient(urllib.error.HTTPError('https://example',429,'x',{},None)))
        attempts=[]
        def call():
            attempts.append(1)
            if len(attempts)<3:raise RuntimeError('Chat endpoint HTTP 429')
            return 'ok'
        with patch('scripts.resilience.time.sleep'):
            self.assertEqual(resilience.retry_transient(call),'ok')
        self.assertEqual(len(attempts),3)

    def test_parallel_work_has_bounded_concurrency(self):
        lock=threading.Lock();active=0;maximum=0
        def work(value):
            nonlocal active,maximum
            with lock:active+=1;maximum=max(maximum,active)
            time.sleep(.02)
            with lock:active-=1
            return value*2
        self.assertEqual(sorted(resilience.parallel_map(work,range(8),3)),list(range(0,16,2)))
        self.assertGreater(maximum,1)
        self.assertLessEqual(maximum,3)
        with self.assertRaises(ValueError):list(resilience.parallel_map(work,[1],9))

    def test_failure_stops_submitting_new_work(self):
        started=[];lock=threading.Lock()
        def work(value):
            with lock:started.append(value)
            if value==0:
                time.sleep(.02)
                raise RuntimeError('failure')
            time.sleep(.08)
        with self.assertRaisesRegex(RuntimeError,'failure'):
            list(resilience.parallel_map(work,range(10),2))
        self.assertEqual(sorted(started),[0,1])
