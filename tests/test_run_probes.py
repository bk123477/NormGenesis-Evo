import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts import run_probes


class ProbeResumeTests(unittest.TestCase):
    def test_incomplete_probe_file_is_preserved_and_rebuilt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'.env').write_text('');study=root/'study';study.mkdir()
            job=root/'job';job.mkdir();(job/'run.sqlite').touch()
            (study/'study-manifest.json').write_text(json.dumps({'jobs':[{'split':'test','condition':'evo',
                'family':'test-family','model_index':1,'output':str(job)}]}))
            out=root/'probes';out.mkdir();path=out/'test-family-model1.jsonl'
            path.write_text('{"id":"first"}\n{"id":')
            def rebuild(run,dest):
                Path(dest).write_text(''.join(json.dumps({'id':str(i)})+'\n' for i in range(16)))
            old=Path.cwd()
            try:
                with patch.object(run_probes,'ROOT',root),patch.object(run_probes.core,'events',return_value=[{},{}]), \
                     patch.object(run_probes.evaluation,'probes',side_effect=rebuild),patch('builtins.print'):
                    run_probes.execute(study,out,workers=2)
                self.assertEqual(len(path.read_text().splitlines()),16)
                backup=list(out.glob(path.name+'.partial.*'))
                self.assertEqual(len(backup),1)
                self.assertTrue(backup[0].read_text().endswith('{"id":'))
            finally:os.chdir(old)
