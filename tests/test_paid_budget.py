import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from normgenesis.budget import reserve, settle


class PaidBudgetTests(unittest.TestCase):
    def test_concurrent_reservations_cannot_overrun_cap(self):
        from concurrent.futures import ThreadPoolExecutor
        with tempfile.TemporaryDirectory() as tmp:
            policy,ledger=Path(tmp)/'policy.json',Path(tmp)/'ledger.sqlite'
            policy.write_text(json.dumps({'cap_usd':.0022,'models':{'test':{'prompt':1,'completion':1}},'max_input_bytes':100,'max_output_tokens':20}))
            def attempt(_):
                try:return reserve('test',{'messages':[],'max_tokens':10},policy,ledger)[0]
                except RuntimeError:return None
            with ThreadPoolExecutor(max_workers=8) as pool:results=list(pool.map(attempt,range(8)))
            self.assertEqual(sum(x is not None for x in results),2)
            with sqlite3.connect(ledger) as db:
                self.assertLessEqual(db.execute('select sum(charged_micro) from spend').fetchone()[0],2200)

    def test_global_cap_restart_and_unknown_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy,ledger = Path(tmp)/'policy.json',Path(tmp)/'ledger.sqlite'
            policy.write_text(json.dumps({'cap_usd':.0022,'models':{'test':{'prompt':1,'completion':1}},'max_input_bytes':100,'max_output_tokens':20}))
            body={'messages':[], 'max_tokens':10}
            one,_=reserve('test',body,policy,ledger)
            reserve('test',body,policy,ledger)
            with self.assertRaises(RuntimeError):
                reserve('test',body,policy,ledger)
            with self.assertRaises(RuntimeError):
                settle(one,{},ledger)
            with self.assertRaises(RuntimeError):
                reserve('test',body,policy,ledger)
            settle(one,{'cost':.00001},ledger)
            reserve('test',body,policy,ledger)
            with self.assertRaises(ValueError):
                reserve('paid-other',body,policy,ledger)
            with self.assertRaises(ValueError):
                reserve('test',dict(body,max_tokens=21),policy,ledger)
