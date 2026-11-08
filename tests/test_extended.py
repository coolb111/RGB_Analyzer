"""Regression tests for matched RGB category sets and optional models."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from test_automatic import fixture
from backend.auto_training import candidates, make_pipeline, train_best
from backend.dataset import build_dataset, FEATURE_COLUMNS, TARGETS
from backend.feature_engineering import expand_rgb


class ExtendedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = build_dataset(fixture())
        cls.frame = pd.DataFrame(cls.dataset['rows'])
        cls.X = cls.frame[FEATURE_COLUMNS]
        cls.y = cls.frame[TARGETS].to_numpy()

    def test_channel_ties_and_thresholds(self):
        X = self.X.iloc[:4].copy()
        X[['mean_r','mean_g','mean_b']] = [[100,100,100],[200,100,20],[100,99,20],[10,100,180]]
        X['palette_entropy'] = [0.1,0.5,0.9,0.5]
        X['dominant_color_share'] = [0.1,0.3,0.8,0.3]
        X['dominant_channel'] = ['R','R','R','B']
        features = expand_rgb(X, additional_categories=True)
        self.assertEqual(features.channel_order.tolist(), ['tie','R>G>B','tie','B>G>R'])
        self.assertEqual(features.palette_diversity.tolist(), ['low','medium','high','medium'])
        self.assertEqual(features.dominant_intensity.tolist(), ['weak','moderate','strong','moderate'])
        self.assertEqual(features.rgb_balance.tolist(), ['balanced','R-dominant','mixed','B-dominant'])
        self.assertFalse(set(TARGETS) & set(features.columns))

    def test_sets_and_unseen_onehot_categories(self):
        expected = [set(), {'brightness_band','dominant_channel','color_bias'}, {'brightness_band','dominant_channel','color_bias','channel_order','palette_diversity','dominant_intensity','rgb_balance'}]
        for feature_set, required in zip('ABC', expected):
            encoding = 'drop' if feature_set == 'A' else 'onehot'
            pipe = make_pipeline(Ridge(alpha=10), scaling='standard', encoding=encoding, feature_set=feature_set).fit(self.X.iloc[:16], self.y[:16])
            frame = pipe.named_steps['statistics'].transform(self.X.iloc[16:])
            categories = set(frame.select_dtypes(exclude=np.number).columns)
            self.assertTrue(required <= categories)
            if feature_set == 'A':
                self.assertNotIn('categories', pipe.named_steps['preprocessing'].named_transformers_)
            unseen = self.X.iloc[16:].copy()
            unseen.loc[:, 'dominant_channel'] = 'unseen'
            self.assertEqual(pipe.predict(unseen).shape, (len(unseen),5))

    def test_all_model_families_and_matched_settings(self):
        options, _ = candidates()
        names = {option['name'] for option in options}
        self.assertTrue({'Lasso','ElasticNet','GradientBoostingRegressor','AdaBoostRegressor','BaggingRegressor','KNeighborsRegressor','SVR','MLPRegressor'} <= names)
        for name in names - {'DummyRegressor'}:
            selected = [item for item in options if item['name'] == name]
            self.assertEqual({item['settings']['feature_set'] for item in selected}, set('ABC'))
            self.assertGreaterEqual(len({str(item['parameters']) for item in selected}), 2)

    def test_optional_import_failures_are_reported(self):
        with patch.dict('sys.modules', {'catboost': None, 'lightgbm': None}):
            options, unavailable = candidates()
        self.assertFalse({'CatBoostRegressor','LGBMRegressor'} & {item['name'] for item in options})
        self.assertTrue(any('CatBoostRegressor' in reason for reason in unavailable))
        self.assertTrue(any('LGBMRegressor' in reason for reason in unavailable))

    def test_matched_comparison_and_training(self):
        options = [item for item in candidates()[0] if item['name'] == 'Ridge' and item['settings']['scaling'] == 'standard' and item['parameters']['alpha'] == 1.0]
        pipeline, metadata = train_best(self.dataset, candidate_list=options)
        self.assertEqual(len(options),3)
        self.assertEqual(metadata['feature_set_pairwise']['C_minus_A']['paired_configurations'],1)
        self.assertTrue(all(metadata['feature_set_comparison'][key] is not None for key in 'ABC'))
        self.assertEqual(metadata['selection_cv_mae'], min(x['cv_mae'] for x in metadata['comparisons']))
        self.assertEqual(pipeline.predict(self.X.iloc[:1]).shape,(1,5))

    def test_extended_set_isolation_and_active_prediction(self):
        choices = [item for item in candidates()[0] if item['name'] == 'Ridge' and item['settings']['feature_set'] == 'C' and item['settings']['scaling'] == 'standard' and item['parameters']['alpha'] == 1.0]
        pipe, first = train_best(self.dataset, candidate_list=choices)
        modified = {'rows': [dict(row) for row in self.dataset['rows']], 'summary': self.dataset['summary']}
        for index in first['split_indices']['test']:
            for target in TARGETS:
                modified['rows'][index][target] = 100 - modified['rows'][index][target]
        _, second = train_best(modified, candidate_list=choices)
        self.assertEqual(first['selection_cv_mae'], second['selection_cv_mae'])
        self.assertEqual(first['settings']['feature_set'], 'C')
        self.assertEqual(pipe.predict(self.X.iloc[:1]).shape, (1,5))


if __name__ == '__main__':
    unittest.main()
