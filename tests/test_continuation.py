import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts import continue_openrouter as worker
from normgenesis.backend import RateLimited, QuotaExhausted


class ContinuationTests(unittest.TestCase):
    def test_provider_failure_tries_other_model_but_quota_stops(self):
        original = Path.cwd()
        try:
            for error, count in [(RateLimited('busy'), 2), (QuotaExhausted('empty'), 1)]:
                with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    (root/'.env').write_text('')
                    (root/'outputs/openrouter').mkdir(parents=True)
                    with patch.object(worker, 'ROOT', root), patch.object(worker, 'run', side_effect=[error, {}]) as run, patch.object(worker, 'summarize', return_value={}), patch('builtins.print'):
                        worker.main()
                    self.assertEqual(run.call_count, count)
                    status = json.loads((root/'outputs/openrouter/progress.json').read_text())
                    self.assertNotEqual(status['state'], 'pilots_complete')
                    os.chdir(original)
        finally:
            os.chdir(original)
