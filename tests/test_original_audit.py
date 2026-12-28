import json
from pathlib import Path
import tempfile
import unittest
from scripts.audit_original import audit


class OriginalAuditTests(unittest.TestCase):
    def test_escaped_lines_duplicates_and_missing_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'dataset/US'
            folder.mkdir(parents=True)
            row = dict(scenario='setting', situation='summary', dialogue='A: hello\\nB: hi', category='greeting', norm='x')
            other = dict(row, dialogue='A: hello\nB: hi')
            (folder/'data.json').write_text(json.dumps([row, other, {}]))
            result = audit(tmp)
            self.assertEqual(result['total_records'], 3)
            self.assertEqual(result['global_duplicate_dialogue_excess'], 1)
            self.assertEqual(result['files'][0]['literal_newline_records'], 1)
            self.assertEqual(result['files'][0]['missing_required_text'], 1)
