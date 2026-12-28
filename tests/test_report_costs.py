import json
from pathlib import Path
import tempfile
import unittest
from normgenesis.core import connect
from scripts.report_costs import report


class CostReportTests(unittest.TestCase):
    def test_rejected_raw_response_cost_is_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'run';run.mkdir()
            (root/'study-manifest.json').write_text(json.dumps({'jobs':[{'condition':'evo','output':str(run)}]}))
            db=connect(run/'run.sqlite');db.execute('INSERT INTO raw_responses VALUES (?,?)',('1',json.dumps({'usage':{'cost':.001,'prompt_tokens':10,'completion_tokens':2}})));db.commit();db.close()
            r=report(root)['conditions']['evo']
            self.assertEqual(r['reported_cost_usd'],.001)
            self.assertEqual(r['requests_with_usage'],1)
            self.assertEqual(r['completed_runs'],0)

    def test_judge_outcomes_are_reported_as_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'run';run.mkdir()
            (root/'study-manifest.json').write_text(json.dumps({'jobs':[{'condition':'evo','output':str(run)}]}))
            db=connect(run/'run.sqlite')
            db.execute('INSERT INTO events VALUES (?,?)',('event',json.dumps({'turns':[{}],'judge':{'outcome':'repair'}})))
            db.execute('INSERT INTO calls VALUES (?,?,?,?,?)',('retry','{}','{}','{}','judge_validation_retry'))
            db.execute('CREATE TABLE recovery_audit (id TEXT PRIMARY KEY, payload TEXT)')
            db.execute('INSERT INTO recovery_audit VALUES (?,?)',('id','{}'))
            db.commit();db.close()
            result=report(root)
            self.assertEqual(result['conditions']['evo']['judge_outcomes']['repair'],1)
            self.assertEqual(result['conditions']['evo']['validation_retry_json_calls'],1)
            self.assertEqual(result['conditions']['evo']['float_normalizations'],1)
            self.assertIn('uncalibrated',result['caveat'])
