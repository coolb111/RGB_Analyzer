"""Native CatBoost categories, common splits and single-image inference."""
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.multioutput import MultiOutputRegressor

from test_boosting import sample_dataset
from backend.auto_training import candidates, split_dataset, train_best
from backend.catboost_preprocessing import MISSING_CATEGORY, NativeCategories
from backend.dataset import FEATURE_COLUMNS, TARGETS
from backend.manual_experiments import build_manual, run_cv, run_test
from backend.model_store import ModelStore


class NativeCatBoostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = sample_dataset()
        cls.frame = pd.DataFrame(cls.dataset['rows'])
        cls.X = cls.frame[FEATURE_COLUMNS].copy()
        cls.y = cls.frame[TARGETS].to_numpy(dtype=float)

    def config(self, encoding='native'):
        return {'model': 'CatBoostRegressor', 'parameters': {'iterations': 10, 'depth': 3, 'one_hot_max_size': 3, 'random_seed': 13},
                'preprocessing': {'encoding': encoding, 'feature_set': 'manual', 'features': ['mean_r','mean_g','dominant_channel','brightness_band'],
                                  'scaling': 'standard', 'missing': 'median', 'outliers': 'quantile'}}

    def test_named_features_missing_values_and_five_outputs(self):
        X=self.X.copy();X['dominant_channel']=X['dominant_channel'].astype(object)
        X.loc[X.index[0],'dominant_channel']=None;X.loc[X.index[1],'dominant_channel']=''
        pipe,settings=build_manual(self.config())
        self.assertIsInstance(pipe.named_steps['model'],MultiOutputRegressor)
        fitted=clone(pipe).fit(X.iloc[:16],self.y[:16])
        transformed=fitted[:-1].transform(X.iloc[:3])
        self.assertEqual(list(transformed.columns),settings['preprocessing']['effective_features'])
        self.assertEqual(list(fitted.named_steps['model'].estimator.get_params()['cat_features']),settings['preprocessing']['categorical_features'])
        self.assertEqual(transformed['dominant_channel'].iloc[:2].tolist(),[MISSING_CATEGORY,MISSING_CATEGORY])
        self.assertTrue(pd.api.types.is_numeric_dtype(transformed['mean_r']))
        self.assertTrue(all(isinstance(x,str) for x in transformed['brightness_band']))
        unseen=X.iloc[16:18].copy();unseen.loc[unseen.index[0],'dominant_channel']='unseen'
        self.assertEqual(fitted.predict(unseen).shape,(2,5))
        self.assertEqual(len(fitted.named_steps['model'].estimators_),5)
        self.assertTrue(all(e.get_params()['one_hot_max_size']==3 for e in fitted.named_steps['model'].estimators_))
        with tempfile.TemporaryDirectory() as folder:
            store=ModelStore(folder);store.save(fitted,{'features':FEATURE_COLUMNS})
            features=X.iloc[16].to_dict()
            actual,_=store.predict(dict(reversed(list(features.items()))))
            np.testing.assert_allclose(actual,fitted.predict(X.iloc[[16]])[0])

    def test_three_encodings_and_training_only_folds(self):
        train,test,folds=split_dataset(self.frame)
        expected=[set(train[fit]) for fit,_ in folds]
        for encoding in ('native','onehot','drop'):
            with self.subTest(encoding=encoding):
                config=self.config(encoding);pipe,settings=build_manual(config)
                self.assertEqual(settings['preprocessing']['features'],config['preprocessing']['features'])
                if encoding=='native':
                    self.assertIsInstance(pipe.named_steps['preprocessing'],NativeCategories)
                    observed=[];original=NativeCategories.fit
                    def tracked(transformer,X,y=None):observed.append(set(X.index));return original(transformer,X,y)
                    with patch.object(NativeCategories,'fit',tracked):result=run_cv(self.dataset,config,lambda _:None)
                    self.assertEqual(observed,expected)
                else:
                    self.assertIsInstance(pipe.named_steps['preprocessing'],ColumnTransformer)
                    self.assertEqual('categories' in [x[0] for x in pipe.named_steps['preprocessing'].transformers],encoding=='onehot')
                    result=run_cv(self.dataset,config,lambda _:None)
                self.assertEqual(len(result['cv_metrics']),5)
                self.assertEqual(len(run_test(self.dataset,result)['metrics']),5)
                rebuilt,again=build_manual(result['settings'])
                self.assertEqual(again,result['settings'])
                self.assertEqual(rebuilt.fit(self.X.iloc[train],self.y[train]).predict(self.X.iloc[test]).shape,(len(test),5))

    def test_automatic_variants_share_original_split_and_cv_selection(self):
        options=[item for item in candidates()[0] if item['name']=='CatBoostRegressor']
        selected=[next(item for item in options if item['settings']['encoding']==enc and item['settings']['feature_set']==feature)
                  for enc,feature in [('drop','A'),('onehot','C'),('native','C')]]
        for item in selected:item['pipeline'].named_steps['model'].estimator.set_params(iterations=10)
        fitted,meta=train_best(self.dataset,candidate_list=selected)
        self.assertEqual({row['settings']['encoding'] for row in meta['comparisons']},{'drop','onehot','native'})
        self.assertTrue(all('error' not in row for row in meta['comparisons']),meta['comparisons'])
        self.assertEqual(meta['selection_cv_mae'],min(row['cv_mae'] for row in meta['comparisons']))
        self.assertEqual(fitted.predict(self.X.iloc[:1]).shape,(1,5))
        train,test,folds=split_dataset(self.frame)
        self.assertEqual(meta['split_indices']['train'],train.tolist());self.assertEqual(meta['split_indices']['test'],test.tolist())
        altered={'rows':[dict(row) for row in self.dataset['rows']],'summary':self.dataset['summary']}
        for index in test:
            for target in TARGETS:altered['rows'][index][target]=100-altered['rows'][index][target]
        _,again=train_best(altered,candidate_list=selected)
        self.assertEqual([x['cv_mae'] for x in meta['comparisons']],[x['cv_mae'] for x in again['comparisons']])
        native_model,native_meta=train_best(self.dataset,candidate_list=[selected[2]])
        self.assertEqual(native_meta['settings']['encoding'],'native')
        with tempfile.TemporaryDirectory() as folder:
            store=ModelStore(folder);store.save(native_model,native_meta)
            row=self.X.iloc[0].to_dict();predicted,_=store.predict(dict(reversed(list(row.items()))))
            np.testing.assert_allclose(predicted,native_model.predict(self.X.iloc[[0]])[0])


if __name__=='__main__':unittest.main()
