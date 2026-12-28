import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch
from normgenesis.backend import Backend, QuotaExhausted, RateLimited
from normgenesis.core import connect


class FreeBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = connect(Path(self.tmp.name)/'run.sqlite')
        self.config = dict(backend='api', model='test/model:free', free_only=True,
                           temperature=0, max_tokens=10, max_calls=5,
                           base_url_env='TEST_NGE_URL', api_key_env='TEST_NGE_KEY')
        self.env = patch.dict(os.environ, TEST_NGE_URL='https://openrouter.ai/api/v1', TEST_NGE_KEY='test-placeholder')
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.db.close()
        self.tmp.cleanup()

    def test_paid_model_rejected_before_network(self):
        self.config['model'] = 'test/paid'
        with patch('urllib.request.urlopen') as network:
            with self.assertRaises(ValueError):
                Backend(self.config, self.db).call('turn', {}, 'test')
            network.assert_not_called()

    def test_zero_quota_never_calls_completion(self):
        quota = io.BytesIO(b'{"data":{"free_model_daily_requests":{"remaining":0}}}')
        with patch('urllib.request.urlopen', return_value=quota) as network:
            with self.assertRaises(QuotaExhausted):
                Backend(self.config, self.db).call('turn', {}, 'test')
            self.assertEqual(network.call_count, 1)
            self.assertTrue(network.call_args.args[0].full_url.endswith('/key'))

    def test_zero_price_guard_and_provider_limit(self):
        quota = io.BytesIO(b'{"data":{"free_model_daily_requests":{"remaining":1}}}')
        error = urllib.error.HTTPError('https://openrouter.ai', 429, 'limited', {},
                                      io.BytesIO(b'{"error":{"message":"provider busy"}}'))
        with patch('urllib.request.urlopen', side_effect=[quota, error]) as network, patch('time.sleep'):
            with self.assertRaises(RateLimited):
                Backend(self.config, self.db).call('turn', {}, 'test')
            body = json.loads(network.call_args.args[0].data)
            self.assertEqual(body['provider']['max_price'], {'prompt': 0, 'completion': 0})
            self.assertEqual(network.call_count, 2)
            self.assertEqual(self.db.execute('SELECT count(*) FROM calls').fetchone()[0], 0)
            self.assertEqual(self.db.execute('SELECT count(*) FROM raw_responses').fetchone()[0], 1)

    def test_http_success_with_timeout_error_is_not_a_completion(self):
        quota = io.BytesIO(b'{"data":{"free_model_daily_requests":{"remaining":1}}}')
        failure = io.BytesIO(b'{"error":{"code":504,"message":"Upstream idle timeout exceeded"}}')
        with patch('urllib.request.urlopen', side_effect=[quota, failure]), patch('time.sleep'):
            with self.assertRaises(RateLimited):
                Backend(self.config, self.db).call('update', {}, 'test')
        self.assertEqual(self.db.execute('SELECT count(*) FROM calls').fetchone()[0], 0)
        self.assertEqual(self.db.execute('SELECT count(*) FROM raw_responses').fetchone()[0], 1)
