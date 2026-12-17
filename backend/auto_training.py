"""Deterministic dataset splitting, estimators and evaluation for RGBD."""
import logging
import sys
from dataclasses import dataclass, replace
from functools import lru_cache
from inspect import signature
from itertools import islice, zip_longest

import numpy as np
from pandas import DataFrame
from sklearn.ensemble import (
    AdaBoostRegressor, BaggingRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
    HistGradientBoostingRegressor, RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from .dataset import TRAITS

SEED = 42
MIN_STEPS = 20
PATIENCE = 15
MIN_DELTA = 0.1


@dataclass
class ValidationStop:
    min_steps: int
    patience: int
    min_delta: float
    reference: float = float('inf')
    stale: int = 0

    def update(self, step, score):
        if score < self.reference and score <= self.reference - self.min_delta:
            self.reference = score
            self.stale = 0
        elif step > self.min_steps:
            self.stale += 1
        return self.stale >= self.patience

EARLY_STOPPING_BOOSTERS = frozenset({
    'HistGradientBoostingRegressor', 'CatBoostRegressor', 'XGBRegressor', 'LGBMRegressor',
})
BOOSTERS = EARLY_STOPPING_BOOSTERS | {'GradientBoostingRegressor', 'AdaBoostRegressor'}
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def candidates():
    """One prototype per manual family; user parameters are applied by build_manual."""
    models = [
        ('LinearRegression', LinearRegression(fit_intercept=False)),
        ('Ridge', Ridge(alpha=1., random_state=SEED)),
        ('Lasso', Lasso(alpha=.1, max_iter=3000)),
        ('ElasticNet', ElasticNet(alpha=.1, l1_ratio=.5, max_iter=3000)),
        ('DecisionTreeRegressor', DecisionTreeRegressor(max_depth=3, min_samples_leaf=3, random_state=SEED)),
        ('RandomForestRegressor', RandomForestRegressor(n_estimators=60, max_depth=6, min_samples_leaf=2, random_state=SEED, n_jobs=1)),
        ('ExtraTreesRegressor', ExtraTreesRegressor(n_estimators=60, max_depth=6, min_samples_leaf=2, random_state=SEED, n_jobs=1)),
        ('GradientBoostingRegressor', MultiOutputRegressor(GradientBoostingRegressor(n_estimators=60, max_depth=2, learning_rate=.05, loss='absolute_error', random_state=SEED), n_jobs=1)),
        ('HistGradientBoostingRegressor', MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=60, loss='absolute_error', max_leaf_nodes=7, min_samples_leaf=5, learning_rate=.05, early_stopping=False, random_state=SEED), n_jobs=1)),
        ('AdaBoostRegressor', MultiOutputRegressor(AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=2, random_state=SEED), n_estimators=40, learning_rate=.05, random_state=SEED), n_jobs=1)),
        ('BaggingRegressor', BaggingRegressor(n_estimators=40, max_samples=.7, random_state=SEED, n_jobs=1)),
        ('KNeighborsRegressor', KNeighborsRegressor(n_neighbors=3, weights='distance', n_jobs=1)),
        ('SVR', MultiOutputRegressor(SVR(C=1., epsilon=1.), n_jobs=1)),
    ]
    unavailable = []
    for name, module in (('XGBRegressor', 'xgboost'), ('CatBoostRegressor', 'catboost'), ('LGBMRegressor', 'lightgbm')):
        try:
            if module == 'xgboost':
                from xgboost import XGBRegressor
                model = XGBRegressor(n_estimators=60, max_depth=2, learning_rate=.05, objective='reg:absoluteerror', tree_method='hist', random_state=SEED, n_jobs=1)
            elif module == 'catboost':
                from catboost import CatBoostRegressor
                model = CatBoostRegressor(iterations=60, depth=3, learning_rate=.05, verbose=False, allow_writing_files=False, thread_count=1, random_seed=SEED)
            else:
                from lightgbm import LGBMRegressor
                model = LGBMRegressor(n_estimators=60, objective='regression_l1', num_leaves=7, learning_rate=.05, n_jobs=1, verbosity=-1, random_state=SEED)
            models.append((name, MultiOutputRegressor(model, n_jobs=1)))
        except Exception as error:
            logger.warning('%s unavailable in Python %s: %s: %s', name, sys.executable, type(error).__name__, error, exc_info=True)
            unavailable.append(f'{name}: {type(error).__name__}: {error}')
    return [{'name': name, 'model': model} for name, model in models], unavailable


def regularization_candidate(name, params, fixed, train_size):
    """One nearby, more regularized alternative to the existing configuration."""
    lower_depth = lambda value: max(1, value - 1)
    leaf = lambda value: min(100, value + max(1, value // 2))
    alpha = lambda value: min(1000, max(.1, 3 * value))
    shrink = lambda value: max(.001, .7 * value)
    tree = {'max_depth': lower_depth, 'min_samples_leaf': leaf}
    forest = {**tree, 'max_features': lambda value: max(.05, .75 * value)}
    adjustments = {
        'Ridge': {'alpha': alpha},
        'Lasso': {'alpha': alpha},
        'ElasticNet': {'alpha': alpha},
        'SVR': {'C': lambda value: max(.001, value / 3)},
        'DecisionTreeRegressor': tree,
        'RandomForestRegressor': forest,
        'ExtraTreesRegressor': forest,
        'BaggingRegressor': {'max_samples': lambda value: max(.1, 1 / train_size, .75 * value),
                             'max_features': lambda value: max(.1, .75 * value)},
        'KNeighborsRegressor': {'n_neighbors': lambda value: min(100, train_size, value + max(1, value // 2))},
        'GradientBoostingRegressor': tree,
        'HistGradientBoostingRegressor': {'max_leaf_nodes': lambda value: max(2, value // 2),
                                          'l2_regularization': lambda value: min(100, max(1, 2 * value))},
        'AdaBoostRegressor': {'learning_rate': shrink},
        'CatBoostRegressor': {'depth': lower_depth, 'l2_leaf_reg': lambda value: min(100, max(1, 2 * value))},
        'XGBRegressor': {'max_depth': lower_depth, 'reg_lambda': lambda value: min(100, max(1, 2 * value))},
        'LGBMRegressor': {'num_leaves': lambda value: max(2, value // 2),
                          'reg_lambda': lambda value: min(100, max(1, 2 * value))},
    }
    alternative = {**params, **{key: adjust(params[key]) for key, adjust in adjustments.get(name, {}).items()
                                if key in params and key not in fixed}}
    return alternative if alternative != params else None


def metric_table(actual: np.ndarray, predicted: np.ndarray) -> list[dict]:
    mae = mean_absolute_error(actual, predicted, multioutput='raw_values')
    rmse = np.sqrt(mean_squared_error(actual, predicted, multioutput='raw_values'))
    with np.errstate(divide='ignore', invalid='ignore'):
        r2 = r2_score(actual, predicted, multioutput='raw_values', force_finite=False) if len(actual) > 1 else np.full(5, np.nan)
    return [{'trait': trait, 'mae': float(mae[i]), 'rmse': float(rmse[i]),
             'r2': float(r2[i]) if np.isfinite(r2[i]) else None} for i, trait in enumerate(TRAITS)]


def split_dataset(count: int) -> dict[str, np.ndarray]:
    """Allocate participants once with a seeded permutation."""
    if count < 5:
        raise ValueError('Для обучения нужны минимум пять разных участников.')
    order = np.random.default_rng(SEED).permutation(count)
    sizes, remainder = np.divmod(count * np.array([70, 15, 15]), 100)
    priority = np.argsort(-remainder, kind='stable')
    sizes[priority[:count - sizes.sum()]] += 1
    train, validation, test = np.split(order, np.cumsum(sizes)[:2])
    return {'train': train, 'validation': validation, 'test': test}


def subset(data, indices: np.ndarray):
    return data.iloc[indices] if isinstance(data, DataFrame) else data[indices]


def fit_tabular(pipeline, data, targets: np.ndarray, training: np.ndarray):
    with threadpool_limits(limits=1):
        return pipeline.fit(subset(data, training), targets[training])


def evaluate(model, data, targets: np.ndarray, selections: dict[str, np.ndarray]):
    scores = {}
    with threadpool_limits(limits=1):
        for name, indices in selections.items():
            predicted = np.asarray(model.predict(subset(data, indices)))
            if predicted.shape != (len(indices), len(TRAITS)) or not np.isfinite(predicted).all():
                raise ValueError('Ожидался конечный прогноз пяти шкал OCEAN.')
            scores[name] = metric_table(targets[indices], predicted)
    return scores


def mae_point(step, train_y, train_prediction, val_y, val_prediction):
    point = {'step': int(step)}
    for name, actual, predicted in (('train', train_y, train_prediction),
                                    ('validation', val_y, val_prediction)):
        errors = np.abs(actual - predicted).mean(axis=0)
        point[f'{name}_mae'] = float(errors.mean())
        point[f'{name}_mae_by_trait'] = dict(zip(TRAITS, errors.tolist()))
    return point


def _scored_stages(model, data):
    """Return exact staged predictions for one fitted estimator."""
    name = type(model).__name__
    if name == 'CatBoostRegressor':
        yield from model.staged_predict(data, thread_count=1)
    elif hasattr(model, 'staged_predict'):
        yield from model.staged_predict(data)
    elif name == 'XGBRegressor':
        for step in range(1, model.get_booster().num_boosted_rounds() + 1):
            yield model.predict(data, iteration_range=(0, step))
    elif name == 'LGBMRegressor':
        booster = model.booster_
        for step in range(1, booster.current_iteration() + 1):
            yield booster.predict(data, num_iteration=step, num_threads=1)
    elif isinstance(model, (RandomForestRegressor, ExtraTreesRegressor, BaggingRegressor)):
        matrix = np.asarray(data, dtype=np.float32)
        features = model.estimators_features_ if isinstance(model, BaggingRegressor) else [slice(None)] * len(model.estimators_)
        total = 0.
        for step, (tree, columns) in enumerate(zip(model.estimators_, features, strict=True), 1):
            total = total + tree.predict(matrix[:, columns])
            yield total / step


def _fit_boosting_head(head, train, train_y, validation, val_y, stopping):
    name = type(head).__name__
    if stopping is None or name not in EARLY_STOPPING_BOOSTERS:
        return head.fit(train, train_y)
    stopping = replace(stopping)
    if name == 'CatBoostRegressor':
        class StopCatBoost:
            def after_iteration(self, info):
                score = info.metrics['validation']['MAE'][-1]
                return not stopping.update(info.iteration, score)

        head.set_params(eval_metric='MAE')
        return head.fit(train, train_y, eval_set=(validation, val_y), use_best_model=False,
                        callbacks=[StopCatBoost()])
    if name == 'XGBRegressor':
        from xgboost.callback import TrainingCallback

        class StopXGBoost(TrainingCallback):
            def after_iteration(self, model, epoch, evals_log):
                score = evals_log['validation_0']['mae'][-1]
                return stopping.update(epoch + 1, score)

        head.set_params(eval_metric='mae', callbacks=[StopXGBoost()])
        return head.fit(train, train_y, eval_set=[(validation, val_y)], verbose=False)
    if name == 'LGBMRegressor':
        from lightgbm.callback import EarlyStopException

        def stop_lightgbm(env):
            score = next(score for _, metric, score, *_ in env.evaluation_result_list if metric == 'l1')
            if stopping.update(env.iteration - env.begin_iteration + 1, score):
                # Keep the complete trained prefix for the shared five-target selection.
                raise EarlyStopException(env.iteration, env.evaluation_result_list)

        validation_args = ({'eval_X': validation, 'eval_y': val_y}
                           if 'eval_X' in signature(head.fit).parameters else {'eval_set': [(validation, val_y)]})
        return head.fit(train, train_y, eval_metric='l1', **validation_args, callbacks=[stop_lightgbm])
    limit = head.get_params()['max_iter']
    warmup = min(stopping.min_steps, limit)
    head.set_params(early_stopping=False, warm_start=True, max_iter=warmup)
    head.fit(train, train_y)
    for step, prediction in enumerate(head.staged_predict(validation), 1):
        stopping.update(step, mean_absolute_error(val_y, prediction))
    for step in range(warmup + 1, limit + 1):
        head.set_params(max_iter=step).fit(train, train_y)
        if stopping.update(step, mean_absolute_error(val_y, head.predict(validation))):
            break
    return head


def _predict_at(head, data, step):
    name = type(head).__name__
    if name == 'CatBoostRegressor':
        return head.predict(data, ntree_end=min(step, head.tree_count_), thread_count=1)
    if name == 'XGBRegressor':
        return head.predict(data, iteration_range=(0, min(step, head.get_booster().num_boosted_rounds())))
    if name == 'LGBMRegressor':
        booster = head.booster_
        return booster.predict(data, num_iteration=min(step, booster.current_iteration()), num_threads=1)
    if name == 'HistGradientBoostingRegressor':
        count = head.n_iter_
    elif name == 'GradientBoostingRegressor':
        count = head.n_estimators_
    else:
        count = len(head.estimators_)
    # staged_predict uses the same library-specific prediction rule as the curve.
    return next(islice(head.staged_predict(data), min(step, count)-1, None))


@dataclass
class FittedBoosting:
    heads: list
    iteration: int
    preparation: object | None = None

    def predict(self, data):
        if self.preparation is not None:
            data = self.preparation.transform(data)
        return np.column_stack([_predict_at(head, data, self.iteration) for head in self.heads])


def fit_boosting(prototype, train, train_y, validation, val_y, *, train_offset=0, val_offset=0,
                 preparation=None, settings=None):
    """Select one shared iteration by MAE on the five OCEAN predictions."""
    settings = settings or {}
    stopping = (ValidationStop(settings.get('min_iterations', MIN_STEPS), settings.get('patience', PATIENCE),
                               settings.get('min_delta', MIN_DELTA))
                if type(prototype.estimator).__name__ in EARLY_STOPPING_BOOSTERS
                and settings.get('early_stopping', True) else None)
    with threadpool_limits(limits=1):
        heads = [_fit_boosting_head(clone(prototype.estimator), train, train_y[:, index] - (
                    train_offset[:, index] if isinstance(train_offset, np.ndarray) else train_offset),
                    validation, val_y[:, index] - (
                    val_offset[:, index] if isinstance(val_offset, np.ndarray) else val_offset), stopping)
                 for index in range(len(TRAITS))]
        fitted = MultiOutputRegressor(prototype.estimator)
        fitted.estimators_ = heads
        curve = staged_curve(fitted, train, train_y, validation, val_y,
                             train_offset=train_offset, val_offset=val_offset)
        best = min(curve['points'], key=lambda point: point['validation_mae'])
        curve['best_iteration'] = best['step']
        if stopping is not None:
            curve['stopping'] = {'scope': 'per_trait', 'min_delta': stopping.min_delta, 'patience': stopping.patience}
        return FittedBoosting(heads, best['step'], preparation), curve


def fit_tabular_boosting(pipeline, data, targets, split, settings=None):
    train, validation = split['train'], split['validation']
    preparation = clone(pipeline[:-1])
    with threadpool_limits(limits=1):
        train_features = preparation.fit_transform(subset(data, train), targets[train])
        validation_features = preparation.transform(subset(data, validation))
    return fit_boosting(pipeline[-1], train_features, targets[train],
                        validation_features, targets[validation], preparation=preparation, settings=settings)


def staged_curve(estimator, train, train_y, validation, val_y, *, train_offset=0, val_offset=0):
    heads = estimator.estimators_ if isinstance(estimator, MultiOutputRegressor) else [estimator]
    if not all(hasattr(model, 'staged_predict') or type(model).__name__ in (
            'XGBRegressor', 'LGBMRegressor', 'RandomForestRegressor', 'ExtraTreesRegressor', 'BaggingRegressor')
            for model in heads):
        return None

    def predictions(data):
        stages = [_scored_stages(model, data) for model in heads]
        if len(stages) == 1:
            yield from stages[0]
            return
        previous = [None] * len(stages)
        for current in zip_longest(*stages):
            # Some boosting heads stop earlier. Keep their last fitted prediction.
            previous = [old if new is None else new for old, new in zip(previous, current, strict=True)]
            yield np.column_stack(previous)

    axis = 'trees' if isinstance(estimator, (RandomForestRegressor, ExtraTreesRegressor, BaggingRegressor)) else 'iterations'
    with threadpool_limits(limits=1):
        points = [mae_point(step, train_y, train_pred + train_offset, val_y, val_pred + val_offset)
                  for step, (train_pred, val_pred) in enumerate(zip(predictions(train), predictions(validation), strict=True), 1)]
    return {'axis': axis, 'points': points}


def tabular_curve(model, data, targets, split):
    train, validation = split['train'], split['validation']
    preparation = model[:-1]
    def transformed(indices):
        rows = subset(data, indices)
        return preparation.transform(rows) if preparation.steps else rows
    return staged_curve(model[-1], transformed(train), targets[train],
                        transformed(validation), targets[validation])


def participant_curve(pipeline, data, targets, split):
    order = split['train']
    validation = split['validation']
    estimator = pipeline[-1]
    minimum = estimator.n_neighbors if isinstance(estimator, KNeighborsRegressor) else 1
    sizes = sorted({max(minimum, (len(order) * fraction + 4) // 5) for fraction in range(1, 6)})
    points = []
    for size in sizes:
        training = order[:size]
        model = fit_tabular(clone(pipeline), data, targets, training)
        with threadpool_limits(limits=1):
            points.append(mae_point(size, targets[training], model.predict(subset(data, training)),
                                    targets[validation], model.predict(subset(data, validation))))
    return {'axis': 'participants', 'points': points}
