import os
import random
import unittest
from unittest import mock

import job
import storage
from llm_models import _validate_vectors
from model import ALPHABET


def history(n, seed=0):
    rng = random.Random(seed)
    return [dict(draw_number=i + 1, draw_date='2026-01-01', letter=rng.choice(ALPHABET),
                 digits=''.join(rng.choice('0123456789') for _ in range(6))) for i in range(n)]


class ForecastTests(unittest.TestCase):
    def run_forecast(self, rows, **patches):
        saved = []
        with mock.patch.object(job, 'predictions', return_value=[]), \
             mock.patch.object(job, 'insert_prediction', side_effect=lambda r: saved.append(r) or True), \
             mock.patch.object(job, 'evaluate_deep_models', return_value={'available': False, 'scores': {}}), \
             mock.patch.object(job, 'evaluate_llm_models', **patches):
            message = job.forecast(rows)
        return message, saved

    def test_forecast_targets_next_draw_and_is_deterministic(self):
        rows = history(60)
        _, first = self.run_forecast(rows, return_value={'scores': {}})
        _, second = self.run_forecast(rows, return_value={'scores': {}})
        self.assertEqual(first[0]['draw_number'], 61)
        self.assertEqual(first[0]['training_max_draw'], 60)
        self.assertEqual(first[0]['predicted_letter'], second[0]['predicted_letter'])
        self.assertEqual(first[0]['predicted_digits'], second[0]['predicted_digits'])
        self.assertIn(first[0]['predicted_letter'], ALPHABET)
        self.assertRegex(first[0]['predicted_digits'], r'^[0-9]{6}$')

    def test_llm_benchmark_failure_does_not_block_forecast(self):
        message, saved = self.run_forecast(history(60), side_effect=RuntimeError('boom'))
        self.assertEqual(len(saved), 1)
        self.assertIn('saved', message)
        self.assertFalse(saved[0]['probabilities']['llm']['available'])

    def test_existing_forecast_is_not_overwritten(self):
        with mock.patch.object(job, 'predictions', return_value=[{'draw_number': 61}]), \
             mock.patch.object(job, 'insert_prediction') as insert:
            self.assertIn('already saved', job.forecast(history(60)))
            insert.assert_not_called()

    def test_invalid_stored_draw_fails_loudly(self):
        rows = history(30)
        rows[5]['digits'] = '12'
        with self.assertRaises(ValueError):
            job.validate_history(rows)


class ConfigTests(unittest.TestCase):
    def test_start_draw_validation(self):
        with mock.patch.dict(os.environ, {'NYX_START_DRAW': ''}):
            with self.assertRaises(SystemExit):
                job.start_draw_from_env()
        with mock.patch.dict(os.environ, {'NYX_START_DRAW': '6157'}):
            self.assertEqual(job.start_draw_from_env(), 6157)

    def test_missing_private_config_raises(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                storage.config('SUPABASE_SERVICE_ROLE_KEY')
            with self.assertRaises(RuntimeError):
                storage.config('SUPABASE_URL')

    def test_public_client_cannot_write(self):
        with self.assertRaises(ValueError):
            storage.api('POST', 'draws', data={}, private=False)


class LlmParsingTests(unittest.TestCase):
    PAYLOAD = '{"vectors":[' + ','.join(
        ['[' + ','.join(['1'] * size) + ']' for size in (25, 10, 10, 10, 10, 10, 10)]) + ']}'

    def test_plain_json(self):
        self.assertEqual(len(_validate_vectors(self.PAYLOAD)), 7)

    def test_markdown_fenced_json(self):
        self.assertEqual(len(_validate_vectors('```json\n' + self.PAYLOAD + '\n```')), 7)

    def test_json_with_prose(self):
        self.assertEqual(len(_validate_vectors('Here you go: ' + self.PAYLOAD + ' Hope it helps.')), 7)

    def test_rejects_garbage(self):
        with self.assertRaises(ValueError):
            _validate_vectors('no json here')


if __name__ == '__main__':
    unittest.main()
