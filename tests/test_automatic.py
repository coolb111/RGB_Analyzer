"""Synthetic-only checks: python -m unittest discover -s tests -v."""
import csv
import io
import json
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

from backend.auto_training import candidates, make_pipeline, split_dataset, train_best
from backend.dataset import FEATURE_COLUMNS, NUMERIC_COLUMNS, TARGETS, build_dataset, read_scores
from backend.model_store import ModelStore, TrainingLock
from backend.preprocessing import StatisticalPreparation
from backend.rgb_features import extract_rgb_features
from backend.service import AnalysisService, create_router


def image_bytes(index=1):
    image = Image.new('RGB', (16, 16), ((index * 11) % 256, (index * 31) % 256, (index * 67) % 256))
    image.paste(((index * 17) % 256, 30, 240), (0, 0, 8, 8))
    output = io.BytesIO()
    image.save(output, format='PNG')
    return output.getvalue()


def fixture(with_csv=True, groups=False, extra=None):
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w') as archive:
        scores = io.StringIO()
        writer = csv.writer(scores)
        writer.writerow(['photo_name', *TARGETS, *(['participant_id'] if groups else [])])
        for i in range(24):
            archive.writestr(f'images/fake_{i}.png', image_bytes(i))
            writer.writerow([f'fake_{i}', 20 + i, 60 - i, 30 + i / 2, 40 + i, 80 - i, *([f'p{i // 2}'] if groups else [])])
        if with_csv:
            archive.writestr('scores.csv', scores.getvalue())
        if extra:
            for name, content in extra.items():
                archive.writestr(name, content)
    return output.getvalue()


def small_candidates():
    return [
        {'name': 'DummyRegressor', 'settings': {'scaling': 'none', 'encoding': 'drop', 'clip': False, 'missing': 'median'}, 'parameters': {}, 'pipeline': make_pipeline(DummyRegressor(), encoding='drop')},
        {'name': 'Ridge', 'settings': {'scaling': 'standard', 'encoding': 'onehot', 'clip': False, 'missing': 'median'}, 'parameters': {'alpha': 10}, 'pipeline': make_pipeline(Ridge(alpha=10), scaling='standard')},
    ]


class DatasetTests(unittest.TestCase):
    def test_feature_schema_and_exact_solid_color(self):
        features = extract_rgb_features(Image.new('RGB', (4, 4), (255, 0, 0)))
        self.assertEqual(set(features), set(FEATURE_COLUMNS))
        self.assertEqual(features['mean_r'], 255)
        self.assertEqual(features['mean_g'], 0)
        self.assertEqual(features['brightness'], 85)
        self.assertEqual(features['std_r'], 0)
        self.assertEqual(features['dominant_channel'], 'R')

    def test_matching_and_groups(self):
        dataset = build_dataset(fixture(groups=True))
        self.assertEqual(dataset['summary']['matched'], 24)
        self.assertEqual(dataset['rows'][0]['participant_id'], 'p0')
        self.assertTrue(set(TARGETS).isdisjoint(FEATURE_COLUMNS))
        self.assertFalse(any(c.endswith('_model') for c in FEATURE_COLUMNS))

    def test_duplicates_bad_images_and_missing_scores(self):
        data = build_dataset(fixture(extra={'other/fake_0.jpg': image_bytes(0), 'bad.png': b'bad', 'unmatched.png': image_bytes(40), 'copy.png': image_bytes(1)}))
        self.assertEqual(data['summary']['duplicate_images'], 2)
        self.assertEqual(data['summary']['invalid_images'], 1)
        self.assertEqual(data['summary']['duplicate_content'], 1)
        self.assertEqual(data['summary']['images_without_scores'], 1)
        self.assertEqual(data['summary']['matched'], 23)
        self.assertEqual(data['summary']['excluded_images'], data['summary']['images_total'] - 23)

    def test_duplicate_scores_and_ranges(self):
        content = ('id,O_test,C_test,E_test,A_test,N_test\na,1,2,3,4,5\na,2,3,4,5,6\nb,101,1,1,1,1\nc,10,20,30,40,50\n').encode()
        scores, _, count, issues, duplicates = read_scores(content)
        self.assertEqual(list(scores), ['c'])
        self.assertEqual(count, 4)
        self.assertEqual(duplicates, 2)
        self.assertTrue(issues)

    def test_missing_files_are_reported(self):
        content = ('id,O_test,C_test,E_test,A_test,N_test\nabsent,1,2,3,4,5\n').encode()
        data = build_dataset(fixture(with_csv=False, extra={'scores.csv': content}))
        self.assertEqual(data['summary']['missing_files'], 1)
        self.assertEqual(data['summary']['matched'], 0)

    def test_zip_without_csv_still_has_statistics(self):
        data = build_dataset(fixture(with_csv=False))
        self.assertEqual(len(data['rows']), 24)
        self.assertIn('нет CSV', data['summary']['csv_error'])


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = build_dataset(fixture(groups=True))

    def test_group_separation_at_both_levels(self):
        frame = pd.DataFrame(self.dataset['rows'])
        train, test, folds = split_dataset(frame)
        self.assertFalse(set(frame.iloc[train].participant_id) & set(frame.iloc[test].participant_id))
        for fitting, validation in folds:
            self.assertFalse(set(frame.iloc[train].iloc[fitting].participant_id) & set(frame.iloc[train].iloc[validation].participant_id))

    def test_preprocessing_uses_training_statistics(self):
        frame = pd.DataFrame(self.dataset['rows'])[FEATURE_COLUMNS]
        prep = StatisticalPreparation(numeric_columns=NUMERIC_COLUMNS, clip_outliers=True).fit(frame.iloc[:12])
        median = prep.fill_values_.copy()
        bounds = prep.upper_.copy()
        held = frame.iloc[12:].copy()
        held.loc[:, 'mean_r'] = np.nan
        held.loc[:, 'mean_g'] = 1e10
        prep.transform(held)
        pd.testing.assert_series_equal(prep.fill_values_, median)
        pd.testing.assert_series_equal(prep.upper_, bounds)
        self.assertEqual(median['mean_r'], frame.iloc[:12].mean_r.median())

    def test_selection_test_isolation_and_persistence(self):
        pipeline, metadata = train_best(self.dataset, candidate_list=small_candidates())
        successful = [r for r in metadata['comparisons'] if 'cv_mae' in r]
        self.assertEqual(metadata['selection_cv_mae'], min(r['cv_mae'] for r in successful))
        self.assertFalse(set(TARGETS) & set(pipeline.named_steps['statistics'].columns_))
        changed = json.loads(json.dumps(self.dataset))
        for i in metadata['split_indices']['test']:
            for target in TARGETS:
                changed['rows'][i][target] = 100 - changed['rows'][i][target]
        _, second = train_best(changed, candidate_list=small_candidates())
        self.assertEqual(metadata['name'], second['name'])
        self.assertEqual(metadata['selection_cv_mae'], second['selection_cv_mae'])
        with tempfile.TemporaryDirectory() as folder:
            store = ModelStore(folder)
            metadata['estimator_sentinel_test'] = {'missing': float('nan')}
            saved = store.save(pipeline, metadata)
            self.assertEqual(saved['estimator_sentinel_test']['missing'], 'nan')
            self.assertIsNone(ModelStore(folder).load())  # simulated server restart
            loaded = store
            features = self.dataset['rows'][0]
            actual = loaded.predict(dict(reversed(list(features.items()))))[0]
            expected = pipeline.predict(pd.DataFrame([features])[FEATURE_COLUMNS])[0]
            np.testing.assert_allclose(actual, expected)
            self.assertEqual(loaded.load()['metadata']['model_version'], saved['model_version'])

    def test_xgboost_is_optional(self):
        with patch.dict('sys.modules', {'xgboost': None}):
            options, unavailable = candidates()
        self.assertFalse(any(item['name'] == 'XGBRegressor' for item in options))
        self.assertTrue(unavailable)

    def test_training_lock_prevents_concurrent_jobs(self):
        with tempfile.TemporaryDirectory() as folder:
            first = TrainingLock(Path(folder)/'.lock')
            try:
                with self.assertRaises(RuntimeError):
                    TrainingLock(Path(folder)/'.lock')
            finally:
                first.release()
            second = TrainingLock(Path(folder)/'.lock')
            second.release()


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.service = AnalysisService(self.temporary.name)
        app = FastAPI()
        app.include_router(create_router(self.service))
        self.client = TestClient(app)

    def tearDown(self):
        self.service.executor.shutdown(wait=True)
        self.client.close()
        self.temporary.cleanup()

    def wait_job(self, job_id):
        for _ in range(300):
            state = self.client.get(f'/api/jobs/{job_id}').json()
            if state['status'] != 'running': return state
            time.sleep(.05)
        self.fail('Background job timed out')

    def test_missing_model_and_invalid_image(self):
        response = self.client.post('/api/predict-image', files={'file': ('fake.png', image_bytes())})
        self.assertEqual(response.status_code, 409)
        self.assertIn('Нет активной обученной модели', response.json()['error'])

    def test_background_job_persistence_and_prediction(self):
        started, release = threading.Event(), threading.Event()
        def controlled_train(dataset, progress):
            started.set()
            if not release.wait(10): raise RuntimeError('test synchronization timeout')
            return train_best(dataset, progress, candidate_list=small_candidates())
        with patch('backend.service.train_best', controlled_train):
            response = self.client.post('/api/datasets', files={'file': ('fake.zip', fixture())})
            self.assertEqual(response.status_code, 202)
            job_id = response.json()['job_id']
            self.assertTrue(started.wait(10))
            self.assertEqual(self.client.get('/api/model').status_code, 200)
            self.assertEqual(self.client.post('/api/datasets', files={'file': ('fake.zip', fixture())}).status_code, 409)
            release.set()
            state = self.wait_job(job_id)
        self.assertEqual(state['status'], 'completed', state)
        self.assertTrue(state['result']['experiment_log_saved'])
        logs = list((Path(self.temporary.name)/'experiment_logs').glob('*.json'))
        self.assertEqual(len(logs), 1)
        persisted = json.loads(logs[0].read_text(encoding='utf-8'))
        self.assertIn('comparisons', persisted)
        self.assertNotIn('photo_name', logs[0].read_text(encoding='utf-8'))
        self.assertEqual(self.client.get(f'/api/jobs/{job_id}/experiments').status_code, 200)
        self.assertEqual(len(state['result']['test_metrics']), 5)
        self.assertEqual(self.client.get(f'/api/jobs/{job_id}/dataset').json()['summary']['matched'], 24)
        self.assertIn('mean_r', self.client.get(f'/api/jobs/{job_id}/csv').text)
        prediction = self.client.post('/api/predict-image', files={'file': ('fake.png', image_bytes())}).json()
        self.assertEqual(set(prediction['prediction']), set('OCEAN'))
        self.assertTrue(self.client.get('/api/model').json()['available'])
        fresh = AnalysisService(self.temporary.name)
        try:
            self.assertIsNone(fresh.store.load())
        finally:
            fresh.executor.shutdown(wait=True)

    def test_archive_without_csv_does_not_create_model(self):
        response = self.client.post('/api/datasets', files={'file': ('fake.zip', fixture(with_csv=False))})
        state = self.wait_job(response.json()['job_id'])
        self.assertEqual(state['status'], 'completed')
        self.assertIsNone(state['result'])
        self.assertFalse(self.client.get('/api/model').json()['available'])


if __name__ == '__main__':
    unittest.main()
