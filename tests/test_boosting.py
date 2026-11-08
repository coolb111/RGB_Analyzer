"""Synthetic end-to-end checks for optional boosting families."""
import builtins
import csv
import io
import unittest
import zipfile
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.base import clone
from sklearn.multioutput import MultiOutputRegressor

from backend.auto_training import candidates, split_dataset, train_best
from backend.dataset import FEATURE_COLUMNS, TARGETS, build_dataset
from backend.manual_experiments import build_manual, catalog, run_cv
from backend.preprocessing import StatisticalPreparation


def sample_dataset():
    archive_bytes = io.BytesIO()
    with zipfile.ZipFile(archive_bytes, 'w') as archive:
        labels = io.StringIO()
        writer = csv.writer(labels)
        writer.writerow(['photo_name', *TARGETS, 'participant_id'])
        for i in range(24):
            image = Image.new('RGB', (12, 12), ((i * 11) % 256, (i * 23) % 256, (i * 37) % 256))
            image.paste((17, (i * 29) % 256, 200), (0, 0, 6, 6))
            buffer = io.BytesIO(); image.save(buffer, format='PNG')
            archive.writestr(f'images/fake_{i}.png', buffer.getvalue())
            writer.writerow([f'fake_{i}', 20 + i, 60 - i, 30 + i / 2, 40 + i, 80 - i, f'p{i // 2}'])
        archive.writestr('scores.csv', labels.getvalue())
    return build_dataset(archive_bytes.getvalue())


class BoostingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = sample_dataset()
        cls.configs = {
            'CatBoostRegressor': {'iterations': 10, 'depth': 3, 'learning_rate': .1,
                'l2_leaf_reg': 2, 'loss_function': 'MAE', 'random_seed': 21, 'verbose': False},
            'LGBMRegressor': {'n_estimators': 10, 'learning_rate': .1, 'max_depth': 4,
                'num_leaves': 7, 'min_child_samples': 2, 'subsample': .8, 'colsample_bytree': .9,
                'reg_alpha': .2, 'reg_lambda': 2, 'random_state': 21},
        }

    def test_registry_and_manual_cv(self):
        models = {m['name']: m for m in catalog()['models']}
        frame = pd.DataFrame(self.dataset['rows'])
        train, _, folds = split_dataset(frame)
        expected_fit = [set(train[fold_train]) for fold_train, _ in folds]
        for name, params in self.configs.items():
            with self.subTest(model=name):
                self.assertTrue(models[name]['available'], models[name]['reason'])
                config = {'model': name, 'parameters': params, 'preprocessing': {
                    'feature_set': 'C', 'encoding': 'onehot', 'scaling': 'standard', 'missing': 'median'}}
                pipeline, settings = build_manual(config)
                model = pipeline.named_steps['model']
                self.assertIsInstance(model, MultiOutputRegressor)
                for key, value in params.items():
                    self.assertEqual(model.estimator.get_params()[key], value, key)
                observed = []
                original_fit = StatisticalPreparation.fit
                def tracked_fit(transformer, X, y=None):
                    observed.append(set(X.index))
                    return original_fit(transformer, X, y)
                with patch.object(StatisticalPreparation, 'fit', tracked_fit):
                    result = run_cv(self.dataset, config, lambda _: None)
                self.assertEqual(observed, expected_fit)
                self.assertEqual(result['settings']['parameters'], settings['parameters'])
                self.assertEqual(len(result['cv_metrics']), 5)
                self.assertTrue(all(all(m[key] is not None and np.isfinite(m[key]) for key in ('mae', 'rmse', 'r2')) for m in result['cv_metrics']))
                self.assertTrue(all(len(p['predicted']) == 5 for p in result['predictions']))
                fitted = clone(pipeline).fit(frame[FEATURE_COLUMNS].iloc[train], frame[TARGETS].to_numpy()[train])
                self.assertEqual(fitted.predict(frame[FEATURE_COLUMNS].iloc[:2]).shape, (2, 5))
                self.assertEqual(len(fitted.named_steps['model'].estimators_), 5)
                for estimator in fitted.named_steps['model'].estimators_:
                    for key, value in params.items(): self.assertEqual(estimator.get_params()[key], value, key)

    def test_automatic_registry_candidates_really_evaluated(self):
        options, unavailable = candidates()
        self.assertFalse(any(x.startswith(('CatBoostRegressor:', 'LGBMRegressor:')) for x in unavailable), unavailable)
        selected = [next(item for item in options if item['name'] == name and item['settings']['feature_set'] == 'C')
                    for name in self.configs]
        self.assertTrue(all(isinstance(item['pipeline'].named_steps['model'], MultiOutputRegressor) for item in selected))
        _, metadata = train_best(self.dataset, candidate_list=selected)
        for name in self.configs:
            results = [item for item in metadata['comparisons'] if item['name'] == name]
            self.assertEqual(len(results), 1)
            self.assertNotIn('error', results[0], results[0])
            self.assertEqual(len(results[0]['cv_metrics']), 5)
            self.assertTrue(all(all(m[key] is not None and np.isfinite(m[key]) for key in ('mae', 'rmse', 'r2')) for m in results[0]['cv_metrics']))

    def test_import_failure_reports_actual_reason(self):
        original_import = builtins.__import__
        def failing_import(name, *args, **kwargs):
            if name in ('catboost', 'lightgbm'):
                raise ImportError(f'test failure loading {name}')
            return original_import(name, *args, **kwargs)
        with patch('builtins.__import__', side_effect=failing_import):
            with self.assertLogs('backend.auto_training', level='WARNING') as logs:
                _, failures = candidates()
        for name in ('catboost', 'lightgbm'):
            self.assertTrue(any('test failure loading ' + name in entry for entry in logs.output))
            self.assertTrue(any('test failure loading ' + name in entry for entry in failures))

    def test_lightgbm_rejects_zero_depth(self):
        with self.assertRaises(ValueError):
            build_manual({'model': 'LGBMRegressor', 'parameters': {'max_depth': 0}})


if __name__ == '__main__': unittest.main()
