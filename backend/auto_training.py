"""Bounded model selection on training folds, followed by one untouched test."""
import hashlib
import json
import logging
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor,
                              GradientBoostingRegressor, AdaBoostRegressor, BaggingRegressor)
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, ShuffleSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from .dataset import FEATURE_COLUMNS, FEATURE_VERSION, NUMERIC_COLUMNS, TARGETS, TRAITS
from .preprocessing import StatisticalPreparation
from .catboost_preprocessing import FillMissingCategory, NativeCategories, OLD_CATEGORIES, NEW_CATEGORIES

SEED = 42
logger = logging.getLogger(__name__)


def make_pipeline(model, scaling='none', encoding='onehot', clip=False, missing='median', feature_set='B'):
    numeric = {'none': 'passthrough', 'standard': StandardScaler(), 'robust': RobustScaler()}[scaling]
    steps = []
    if encoding == 'native':
        categories = OLD_CATEGORIES + (NEW_CATEGORIES if feature_set == 'C' else [])
        inner = model.estimator if isinstance(model, MultiOutputRegressor) else model
        inner.set_params(cat_features=tuple(categories))
        steps.append(('native_missing', FillMissingCategory()))
        preprocessing = NativeCategories(categories, scaling)
    else:
        transformers = [('numbers', numeric, make_column_selector(dtype_include=np.number))]
        if encoding == 'onehot':
            transformers.append(('categories', OneHotEncoder(handle_unknown='ignore', sparse_output=False), make_column_selector(dtype_exclude=np.number)))
        preprocessing = ColumnTransformer(transformers)
    steps.extend([
        ('statistics', StatisticalPreparation(features='expanded', missing=missing, numeric_columns=NUMERIC_COLUMNS,
                                             clip_outliers=clip, drop_constant=False, category_set='extended' if feature_set == 'C' else 'old')),
        ('preprocessing', preprocessing), ('model', model),
    ])
    return Pipeline(steps)


def candidates(has_missing=False):
    """Small matched A/B/C grids; one worker throughout, no nested parallelism."""
    result = []
    unavailable = []
    def describe_parameters(model):
        params = {}
        for key, value in model.get_params(deep=False).items():
            if hasattr(value, 'get_params'):
                params[key] = describe_parameters(value)
            elif isinstance(value, (tuple, list)) and all(isinstance(x, (str, int, float, bool, type(None))) for x in value):
                params[key] = list(value)
            elif isinstance(value, (str, int, float, bool, type(None))):
                params[key] = value
        return params
    def add(name, model, scaling, feature_set, clip=False, missing='median', encoding=None):
        encoding = encoding or ('drop' if feature_set == 'A' else 'onehot')
        settings = {'scaling': scaling, 'encoding': encoding, 'clip': clip, 'missing': missing, 'feature_set': feature_set}
        parameters = describe_parameters(model)
        result.append({'name': name, 'settings': settings, 'parameters': parameters,
                       'pipeline': make_pipeline(model, scaling, encoding, clip, missing, feature_set)})
    add('DummyRegressor', DummyRegressor(strategy='mean'), 'none', 'A')
    # Two bounded parameter choices per family; preprocessing is appropriate to each family.
    families = [
        ('LinearRegression', 'standard', lambda i: LinearRegression(fit_intercept=bool(i))),
        ('Ridge', 'standard', lambda i: Ridge(alpha=(1., 10.)[i])),
        ('Lasso', 'standard', lambda i: Lasso(alpha=(.1, 1.)[i], max_iter=3000)),
        ('ElasticNet', 'standard', lambda i: ElasticNet(alpha=(.1, 1.)[i], l1_ratio=.5, max_iter=3000)),
        ('DecisionTreeRegressor', 'none', lambda i: DecisionTreeRegressor(max_depth=(3, 7)[i], min_samples_leaf=3, random_state=SEED)),
        ('RandomForestRegressor', 'none', lambda i: RandomForestRegressor(n_estimators=60, max_depth=(6, None)[i], min_samples_leaf=(2, 4)[i], random_state=SEED, n_jobs=1)),
        ('ExtraTreesRegressor', 'none', lambda i: ExtraTreesRegressor(n_estimators=60, max_depth=(6, None)[i], min_samples_leaf=(2, 4)[i], random_state=SEED, n_jobs=1)),
        ('GradientBoostingRegressor', 'none', lambda i: MultiOutputRegressor(GradientBoostingRegressor(n_estimators=60, max_depth=(2, 3)[i], learning_rate=.05, random_state=SEED), n_jobs=1)),
        ('HistGradientBoostingRegressor', 'none', lambda i: MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=(7, 15)[i], min_samples_leaf=5, learning_rate=.05, early_stopping=False, random_state=SEED), n_jobs=1)),
        ('AdaBoostRegressor', 'none', lambda i: MultiOutputRegressor(AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=(2, 3)[i], random_state=SEED), n_estimators=40, learning_rate=.05, random_state=SEED), n_jobs=1)),
        ('BaggingRegressor', 'none', lambda i: BaggingRegressor(n_estimators=40, max_samples=(.7, 1.)[i], random_state=SEED, n_jobs=1)),
        ('KNeighborsRegressor', 'standard', lambda i: KNeighborsRegressor(n_neighbors=(3, 5)[i], weights='distance', n_jobs=1)),
        ('SVR', 'standard', lambda i: MultiOutputRegressor(SVR(C=(1., 10.)[i], epsilon=1.), n_jobs=1)),
        ('MLPRegressor', 'standard', lambda i: MLPRegressor(hidden_layer_sizes=((32,), (64,))[i], alpha=.1, max_iter=200, random_state=SEED, early_stopping=False)),
    ]
    try:
        from xgboost import XGBRegressor
    except Exception as error:
        logger.warning('XGBRegressor unavailable in Python %s: %s: %s', sys.executable, type(error).__name__, error, exc_info=True)
        unavailable.append(f'XGBRegressor: {type(error).__name__}: {error}')
    else:
        families.append(('XGBRegressor', 'none', lambda i: MultiOutputRegressor(XGBRegressor(n_estimators=60, max_depth=(2, 4)[i], learning_rate=.05, objective='reg:squarederror', tree_method='hist', random_state=SEED, n_jobs=1), n_jobs=1)))
    try:
        from catboost import CatBoostRegressor
    except Exception as error:
        logger.warning('CatBoostRegressor unavailable in Python %s: %s: %s', sys.executable, type(error).__name__, error, exc_info=True)
        unavailable.append(f'CatBoostRegressor: {type(error).__name__}: {error}')
    else:
        families.append(('CatBoostRegressor', 'none', lambda i: MultiOutputRegressor(CatBoostRegressor(iterations=60, depth=(3, 5)[i], learning_rate=.05, verbose=False, allow_writing_files=False, thread_count=1, random_seed=SEED), n_jobs=1)))
    try:
        from lightgbm import LGBMRegressor
    except Exception as error:
        logger.warning('LGBMRegressor unavailable in Python %s: %s: %s', sys.executable, type(error).__name__, error, exc_info=True)
        unavailable.append(f'LGBMRegressor: {type(error).__name__}: {error}')
    else:
        families.append(('LGBMRegressor', 'none', lambda i: MultiOutputRegressor(LGBMRegressor(n_estimators=60, num_leaves=(7, 15)[i], learning_rate=.05, n_jobs=1, verbosity=-1, random_state=SEED), n_jobs=1)))
    for name, scaling, factory in families:
        for setting in (0, 1):
            for feature_set in ('A', 'B', 'C'):
                add(name, factory(setting), scaling, feature_set)
        if name == 'CatBoostRegressor':
            for setting in (0, 1):
                for feature_set in ('B', 'C'):
                    add(name, factory(setting), scaling, feature_set, encoding='native')
    # Additional fold-fitted preprocessing alternatives for a bounded subset.
    for feature_set in ('A', 'B', 'C'):
        add('Ridge', Ridge(alpha=10), 'robust', feature_set)
        add('Ridge', Ridge(alpha=10), 'robust', feature_set, clip=True)
        if has_missing:
            add('Ridge', Ridge(alpha=10), 'standard', feature_set, missing='mean')
    return result, unavailable


def metric_table(actual, predicted):
    mae = mean_absolute_error(actual, predicted, multioutput='raw_values')
    rmse = np.sqrt(mean_squared_error(actual, predicted, multioutput='raw_values'))
    with np.errstate(divide='ignore', invalid='ignore'):
        r2 = r2_score(actual, predicted, multioutput='raw_values', force_finite=False) if len(actual) > 1 else np.full(5, np.nan)
    return [{'trait': trait, 'mae': float(mae[i]), 'rmse': float(rmse[i]),
             'r2': float(r2[i]) if np.isfinite(r2[i]) else None} for i, trait in enumerate(TRAITS)]


def split_dataset(frame):
    if len(frame) < 10:
        raise ValueError('Для автоматического обучения нужны минимум 10 однозначно сопоставленных изображений с пятью оценками.')
    grouped = 'participant_id' in frame
    groups = frame['participant_id'] if grouped else None
    if grouped and groups.nunique() < 3:
        raise ValueError('Нужны минимум три разных участника для независимого теста и кросс-валидации.')
    splitter = GroupShuffleSplit if grouped else ShuffleSplit
    train, test = next(splitter(n_splits=1, test_size=.2, random_state=SEED).split(frame, groups=groups))
    if len(test) < 2 or len(train) < 4:
        raise ValueError('После группового разбиения недостаточно строк: нужны минимум 4 для обучения и 2 для теста.')
    training = frame.iloc[train]
    if grouped:
        folds = min(5, training.participant_id.nunique())
        if folds < 2:
            raise ValueError('В обучающей части осталось меньше двух участников.')
        inner = list(GroupKFold(folds).split(training, groups=training.participant_id))
    else:
        folds = min(5, len(training) // 2)
        inner = list(KFold(folds, shuffle=True, random_state=SEED).split(training))
    return train, test, inner


def compare_feature_sets(comparisons):
    """Pair identical models, hyperparameters and numeric preprocessing on common folds."""
    groups = {}
    for record in comparisons:
        settings = record.get('settings', {})
        feature_set = settings.get('feature_set')
        if feature_set not in ('A', 'B', 'C') or 'cv_mae' not in record or record['name'] == 'DummyRegressor' or settings.get('encoding') == 'native':
            continue
        key = json.dumps([record['name'], record['parameters'], settings.get('scaling'), settings.get('clip'), settings.get('missing')], sort_keys=True, default=str)
        groups.setdefault(key, {})[feature_set] = record['cv_mae']
    result = {}
    for left, right in (('A', 'B'), ('A', 'C'), ('B', 'C')):
        deltas = [g[right] - g[left] for g in groups.values() if left in g and right in g]
        result[f'{right}_minus_{left}'] = {
            'paired_configurations': len(deltas),
            'mean_cv_mae_difference': float(np.mean(deltas)) if deltas else None,
            'improved_count': sum(delta < 0 for delta in deltas),
        }
    return result


def train_best(dataset, progress=lambda *args: None, candidate_list=None):
    frame = pd.DataFrame([r for r in dataset['rows'] if all(t in r for t in TARGETS)])
    train, test, folds = split_dataset(frame)
    # Only the explicit extractor schema can enter X, regardless of other columns.
    X = frame[FEATURE_COLUMNS]
    y = frame[TARGETS].to_numpy(dtype=float)
    X_train, y_train = X.iloc[train], y[train]
    options, unavailable = candidates(X_train[NUMERIC_COLUMNS].isna().any().any()) if candidate_list is None else (candidate_list, [])
    comparisons, best, best_score = [], None, float('inf')
    with threadpool_limits(limits=1):
        for index, item in enumerate(options):
            progress(26 + int(60 * index / len(options)), f'Проверка решений: {index + 1} из {len(options)}')
            cv_pred = np.empty_like(y_train)
            try:
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter('always')
                    for fitting, validation in folds:
                        pipeline = clone(item['pipeline']).fit(X_train.iloc[fitting], y_train[fitting])
                        cv_pred[validation] = pipeline.predict(X_train.iloc[validation])
                metrics = metric_table(y_train, cv_pred)
                score = float(np.mean([m['mae'] for m in metrics]))
                if not np.isfinite(score):
                    raise ValueError('Нефинитная метрика')
            except Exception as error:
                comparisons.append({'name': item['name'], 'settings': item['settings'], 'parameters': item['parameters'], 'error': str(error)})
                continue
            warning_messages = list(dict.fromkeys(f'{w.category.__name__}: {w.message}' for w in captured))[:5]
            record = {'name': item['name'], 'settings': item['settings'], 'parameters': item['parameters'], 'cv_mae': score, 'cv_metrics': metrics, 'warnings': warning_messages}
            comparisons.append(record)
            if score < best_score:
                best, best_score = (item, record), score
        if best is None:
            raise ValueError('Не удалось обучить ни одного решения. Проверьте данные.')
        progress(90, 'Финальная оценка на отдельной тестовой части')
        item, record = best
        fitted = clone(item['pipeline']).fit(X_train, y_train)
        predictions = fitted.predict(X.iloc[test])
        test_metrics = metric_table(y[test], predictions)
        baseline = DummyRegressor().fit(X_train, y_train).predict(X.iloc[test])
        baseline_metrics = metric_table(y[test], baseline)
    test_mae = float(np.mean([m['mae'] for m in test_metrics]))
    baseline_mae = float(np.mean([m['mae'] for m in baseline_metrics]))
    dataset_hash = hashlib.sha256(frame[FEATURE_COLUMNS + TARGETS].to_csv(index=False).encode()).hexdigest()
    metadata = {
        'created_at': datetime.now(timezone.utc).isoformat(), 'feature_version': FEATURE_VERSION,
        'features': FEATURE_COLUMNS, 'targets': TARGETS, 'name': record['name'],
        'settings': record['settings'], 'parameters': record['parameters'],
        'selection_metric': 'mean_MAE_OCEAN', 'selection_cv_mae': best_score,
        'cv_metrics': record['cv_metrics'], 'test_metrics': test_metrics,
        'baseline_test_metrics': baseline_metrics, 'test_mae': test_mae, 'baseline_test_mae': baseline_mae,
        'worse_than_baseline': test_mae > baseline_mae + 1e-10,
        'baseline_selected': record['name'] == 'DummyRegressor',
        'seed': SEED, 'folds': len(folds), 'test_fraction': .2, 'grouped': 'participant_id' in frame,
        'rows_used': len(frame), 'train_rows': len(train), 'test_rows': len(test),
        'dataset_summary': dataset['summary'], 'dataset_sha256': dataset_hash,
        'comparisons': comparisons, 'unavailable': unavailable,
        'feature_set_comparison': {key: min((x['cv_mae'] for x in comparisons if x.get('settings', {}).get('feature_set') == key and 'cv_mae' in x and x['name'] != 'DummyRegressor'), default=None) for key in ('A', 'B', 'C')},
        'feature_set_pairwise': compare_feature_sets(comparisons),
        'fit_scope': 'training_partition_only', 'prediction_clipping': False,
        'split_indices': {'train': train.tolist(), 'test': test.tolist(),
                          'cv': [{'train': a.tolist(), 'validation': b.tolist()} for a, b in folds]},
    }
    return fitted, metadata
