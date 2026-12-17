"""Manual pipelines and evaluation on the study's prespecified splits."""
from math import isfinite

import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.multioutput import MultiOutputRegressor

from .auto_training import EARLY_STOPPING_BOOSTERS, MIN_DELTA, MIN_STEPS, PATIENCE, candidates
from .dataset import PARTICIPANT_STATISTICS
from .depth import DEPTH_STAT_COLUMNS
from .preprocessing import StatisticalPreparation, make_scaler, FillMissingCategory, NativeCategories, CORE_CATEGORIES, EXTENDED_CATEGORIES, RGB_DERIVED

# Field: (default, kind, lower, upper, explanation); enums use a list in lower.
N = lambda value, lo, hi, help: (value, 'number', lo, hi, help)
P = lambda value, hi, help: (*N(value, 0, hi, help), 'exclusive_min')
I = lambda value, lo, hi, help: (value, 'integer', lo, hi, help)
B = lambda value, help: (value, 'boolean', None, None, help)
E = lambda value, choices, help: (value, 'enum', choices, None, help)
DEPTH = I(5, 1, None, 'Максимальная глубина дерева')
TREES = I(60, 1, None, 'Количество деревьев')
LEAF = I(2, 1, None, 'Минимум объектов в листе')
RATE = P(.05, None, 'Размер шага обучения')
STOPPING_FIELDS = {
    'early_stopping': B(True, 'Останавливать обучение по Validation MAE'),
    'min_iterations': I(MIN_STEPS, 1, None, 'Число итераций до начала отсчёта patience'),
    'patience': I(PATIENCE, 1, None, 'Число итераций без существенного улучшения'),
    'min_delta': N(MIN_DELTA, 0, None, 'Существенное улучшение Validation MAE в пунктах OCEAN'),
}
SCHEMAS = {
 'LinearRegression': {'fit_intercept': B(True,'Добавить свободный член'), 'positive': B(False,'Неотрицательные коэффициенты')},
 'Ridge': {'alpha': N(1,0,None,'Сила L2-регуляризации'),'fit_intercept': B(True,'Добавить свободный член'),'solver': E('auto',['auto','svd','cholesky','lsqr','sparse_cg','sag'],'Метод решения')},
 'Lasso': {'alpha': N(.1,0,None,'Сила L1-регуляризации'),'fit_intercept': B(True,'Добавить свободный член'),'max_iter': I(3000,1,None,'Максимум итераций')},
 'ElasticNet': {'alpha': N(.1,0,None,'Сила регуляризации'),'l1_ratio': N(.5,0,1,'Доля L1'),'max_iter': I(3000,1,None,'Максимум итераций')},
 'DecisionTreeRegressor': {'max_depth':DEPTH,'min_samples_split': I(2,2,None,'Минимум объектов для разделения'),'min_samples_leaf':LEAF},
 'RandomForestRegressor': {'n_estimators':TREES,'max_depth':DEPTH,'min_samples_split': I(2,2,None,'Минимум для разделения'),'min_samples_leaf':LEAF,'max_features': P(1,1,'Доля признаков'),'bootstrap': B(True,'Обучать на выборках с возвращением')},
 'ExtraTreesRegressor': {'n_estimators':TREES,'max_depth':DEPTH,'min_samples_split': I(2,2,None,'Минимум для разделения'),'min_samples_leaf':LEAF,'max_features': P(1,1,'Доля признаков'),'bootstrap': B(False,'Выборки с возвращением')},
 'GradientBoostingRegressor': {'n_estimators':TREES,'learning_rate':RATE,'max_depth':DEPTH,'min_samples_leaf':LEAF,'subsample': P(1,1,'Доля обучающих строк')},
 'HistGradientBoostingRegressor': {'max_iter': I(60,1,None,'Число итераций'),'learning_rate':RATE,'max_leaf_nodes': I(15,2,None,'Максимум листьев'),'l2_regularization': N(1,0,None,'L2-регуляризация')},
 'AdaBoostRegressor': {'n_estimators':TREES,'learning_rate':RATE,'loss': E('linear',['linear','square','exponential'],'Функция потерь')},
 'BaggingRegressor': {'n_estimators':TREES,'max_samples': P(1,1,'Доля строк'),'max_features': P(1,1,'Доля признаков'),'bootstrap': B(True,'Выборки с возвращением')},
 'KNeighborsRegressor': {'n_neighbors': I(5,1,None,'Количество соседей'),'weights': E('distance',['uniform','distance'],'Вес соседей'),'p': N(2,1,None,'Метрика расстояния')},
 'SVR': {'kernel': E('rbf',['linear','poly','rbf','sigmoid'],'Ядро'),'C': P(1,None,'Сила штрафа'),'epsilon': N(1,0,None,'Допустимая ошибка'),'gamma': E('scale',['scale','auto'],'Коэффициент ядра'),'degree': I(3,0,None,'Степень полинома')},
 'XGBRegressor': {'n_estimators':TREES,'learning_rate':N(.05,0,None,'Размер шага обучения'),'max_depth':I(5,0,None,'Максимальная глубина: 0 без ограничения'),'subsample': N(1,0,1,'Доля строк'),'colsample_bytree': N(1,0,1,'Доля признаков'),'reg_alpha': N(0,0,None,'L1-регуляризация'),'reg_lambda': N(1,0,None,'L2-регуляризация')},
 'CatBoostRegressor': {'iterations':TREES,'depth': I(4,0,16,'Глубина дерева'),'learning_rate':RATE,'l2_leaf_reg': N(3,0,None,'L2-регуляризация'),'random_seed': I(42,0,2**64 - 1,'Начальное значение генератора'),'verbose': B(False,'Выводить ход обучения в журнал'),'one_hot_max_size': I(2,0,65535,'Максимум значений для встроенного One-Hot CatBoost')},
 'LGBMRegressor': {'n_estimators':TREES,'learning_rate':RATE,'max_depth': I(-1,None,None,'Максимальная глубина: ≤0 без ограничения'),'num_leaves': I(15,2,131072,'Максимум листьев'),'min_child_samples': I(20,0,None,'Минимум объектов в листе'),'subsample': P(1,1,'Доля строк'),'colsample_bytree': P(1,1,'Доля признаков'),'reg_alpha': N(0,0,None,'L1-регуляризация'),'reg_lambda': N(1,0,None,'L2-регуляризация'),'random_state': I(42,0,2147483647,'Начальное значение генератора')},
}

def validate_parameter(name, value, kind, lower=None, upper=None, exclusive=None):
    if kind == 'boolean':
        valid = type(value) is bool
    elif kind == 'enum':
        valid = value in lower
    else:
        types = (int,) if kind == 'integer' else (int, float)
        try:
            valid = type(value) in types and isfinite(value)
        except OverflowError:
            valid = False
        if valid and lower is not None:
            valid = value > lower if exclusive == 'exclusive_min' else value >= lower
        if valid and upper is not None:
            valid = value < upper if exclusive == 'exclusive_max' else value <= upper
    if not valid:
        raise ValueError(f'Недопустимое значение параметра {name}.')
    return value


def catalog() -> list[dict]:
    options, unavailable = candidates()
    available = {item['name'] for item in options}
    return [{'name': name, 'available': name in available, 'parameters': {**fields, **STOPPING_FIELDS} if name in EARLY_STOPPING_BOOSTERS else fields,
             'reason': next((item for item in unavailable if item.startswith(name+':')), None)}
            for name, fields in SCHEMAS.items()]


def feature_sets(spec: dict) -> dict[str, list[str]]:
    numbers = [name for name in spec['features'] if name != 'dominant_channel']
    if 'dominant_channel' in spec['features']:
        numeric = numbers + RGB_DERIVED
        return {'A': numeric, 'B': numeric+CORE_CATEGORIES, 'C': numeric+CORE_CATEGORIES+EXTENDED_CATEGORIES}
    return {'A': numbers, 'B': numbers, 'C': numbers}


def build_tabular(config: dict, spec: dict) -> tuple[Pipeline, dict]:
    fields = SCHEMAS.get(config['model']) if isinstance(config.get('model'), str) else None
    if not fields or set(config) - {'model', 'parameters', 'preprocessing', 'representation'}:
        raise ValueError('Некорректные настройки эксперимента.')
    name = config['model']
    models, unavailable = candidates()
    item = next((entry for entry in models if entry['name'] == name), None)
    if item is None:
        reason = next((reason for reason in unavailable if reason.startswith(name + ':')), None)
        raise ValueError(reason or 'Библиотека этой модели недоступна.')
    if name in EARLY_STOPPING_BOOSTERS:
        fields = {**fields, **STOPPING_FIELDS}
    params = config.get('parameters', {})
    if not isinstance(params, dict) or params.keys() - fields.keys():
        raise ValueError('Некорректные гиперпараметры.')
    normalized = {key: validate_parameter(key, params.get(key, default), kind, lower, upper, *options)
                  for key, (default, kind, lower, upper, _, *options) in fields.items()
                  if key not in STOPPING_FIELDS or key in params}
    model = clone(item['model'])
    inner = model.estimator if isinstance(model, MultiOutputRegressor) else model
    if name == 'CatBoostRegressor':
        inner.set_params(loss_function='MAE', allow_const_label=True)
    if name == 'LGBMRegressor':
        inner.set_params(subsample_freq=1)
    inner.set_params(**{key: value for key, value in normalized.items() if key not in STOPPING_FIELDS})
    preparation, prep = build_preprocessing(config, name, spec)
    if prep['encoding']=='native':
        inner.set_params(cat_features=tuple(prep['categorical_features']))
    pipe = Pipeline([*preparation.steps, ('model', model)])
    return pipe, {'model':name,
                  'parameters':normalized, 'preprocessing':prep, 'representation':spec['id']}


def build_preprocessing(config: dict, name: str, spec: dict) -> tuple[Pipeline, dict]:
    prep = config.get('preprocessing', {})
    statistics = prep.get('participant_statistics', []) if isinstance(prep, dict) else []
    spec = participant_spec(spec, statistics)
    sets = feature_sets(spec)
    numbers = sets['A']
    categories = [column for column in sets['C'] if column not in numbers]
    if not isinstance(prep,dict) or set(prep)-{'scaling','missing','constant','encoding','outliers','feature_set','features','effective_features','categorical_features','participant_statistics'}: raise ValueError('Некорректные параметры предобработки.')
    scaling=prep.get('scaling','standard');missing=prep.get('missing','median');encoding=prep.get('encoding','native' if name=='CatBoostRegressor' else 'onehot');outliers=prep.get('outliers','none');feature_set=prep.get('feature_set','C')
    if scaling not in ('none','standard','minmax','robust') or missing not in ('none','mean','median','constant') or encoding not in ('native','onehot','ordinal','drop') or (encoding=='native' and name!='CatBoostRegressor') or outliers not in ('none','quantile','iqr') or feature_set not in ('A','B','C','manual'): raise ValueError('Недопустимая предобработка.')
    constant=prep.get('constant',0)
    validate_parameter('constant', constant, 'number')
    columns=sets.get(feature_set)
    if feature_set=='manual':
        columns=prep.get('features',[])
        if not isinstance(columns,list) or not columns or any(not isinstance(c,str) for c in columns) or len(columns)!=len(set(columns)) or any(c not in sets['C'] for c in columns): raise ValueError('Выберите допустимые входные признаки.')
    selected_columns=list(columns)
    if feature_set!='manual' and 'features' in prep and prep['features']!=selected_columns: raise ValueError('Сохранённый набор признаков несовместим с текущей версией.')
    columns=[c for c in selected_columns if c in numbers] if encoding=='drop' else selected_columns[:]
    if not columns: raise ValueError('После исключения категорий не осталось признаков.')
    if 'color_spec' in spec and not set(columns).intersection(DEPTH_STAT_COLUMNS):
        raise ValueError('Выберите хотя бы один признак глубины RGBD.')
    categorical_columns = [column for column in columns if column in categories]
    for key,expected in (('effective_features',columns),('categorical_features',categorical_columns)):
        if key in prep and prep[key]!=expected: raise ValueError('Сохранённый набор признаков несовместим с текущими настройками.')
    steps=[]
    if encoding=='native':
        if 'dominant_channel' in spec['features']:
            steps.append(('native_missing', FillMissingCategory()))
        transformer=NativeCategories(categorical_columns,scaling)
    else:
        scaler=make_scaler(scaling)
        transformers=[('numbers',scaler,make_column_selector(dtype_include=np.number))]
        if encoding!='drop':
            encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False) if encoding=='onehot' else OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1)
            transformers.append(('categories',encoder,make_column_selector(dtype_exclude=np.number)))
        transformer=ColumnTransformer(transformers)
    preparation=StatisticalPreparation(missing=missing, constant=constant, category_set='extended' if categories else 'raw',
        numeric_columns=[column for column in spec['features'] if column in numbers], clip_outliers=outliers if outliers!='none' else False)
    steps.extend([('statistics',preparation),('selection',ColumnTransformer([('selected','passthrough',columns)],verbose_feature_names_out=False).set_output(transform='pandas')),('preprocessing',transformer)])
    return Pipeline(steps), {'scaling':scaling,'missing':missing,'constant':constant,'encoding':encoding,'outliers':outliers,'feature_set':feature_set,'features':selected_columns,'effective_features':columns,'categorical_features':categorical_columns,'participant_statistics':statistics}


def participant_spec(spec, statistics):
    if (not isinstance(statistics, list) or
            any(not isinstance(stat, str) or stat not in PARTICIPANT_STATISTICS for stat in statistics) or
            len(statistics) != len(set(statistics))):
        raise ValueError('Некорректные статистики фотографий участника.')
    numeric = [name for name in spec['features'] if name != 'dominant_channel']
    return {**spec, 'features': [*spec['features'], *(f'{name}_{stat}' for stat in statistics for name in numeric)]}
