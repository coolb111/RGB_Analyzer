"""Session-only manual experiments; automatic model is never modified."""
import time
import uuid
import warnings
from collections import OrderedDict

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder, OrdinalEncoder
from sklearn.multioutput import MultiOutputRegressor
from threadpoolctl import threadpool_limits

from .auto_training import candidates, split_dataset, metric_table
from .dataset import FEATURE_COLUMNS, NUMERIC_COLUMNS, TARGETS
from .preprocessing import StatisticalPreparation
from .catboost_preprocessing import FillMissingCategory, NativeCategories, OLD_CATEGORIES, NEW_CATEGORIES

NUMBERS = NUMERIC_COLUMNS + ['red_share','blue_share','channel_spread','warm_cool_gap','extreme_pixel_ratio']
ALL_FEATURES = NUMBERS + OLD_CATEGORIES + NEW_CATEGORIES

# Field: (default, kind, lower, upper, explanation); enums use a list in lower.
N = lambda value, lo, hi, help: (value, 'number', lo, hi, help)
I = lambda value, lo, hi, help: (value, 'integer', lo, hi, help)
B = lambda value, help: (value, 'boolean', None, None, help)
E = lambda value, choices, help: (value, 'enum', choices, None, help)
DEPTH=I(5,1,30,'Максимальная глубина дерева')
TREES=I(60,10,500,'Количество деревьев')
LEAF=I(2,1,100,'Минимум объектов в листе')
RATE=N(.05,.001,1,'Размер шага обучения')
SCHEMAS = OrderedDict([
 ('LinearRegression', {'fit_intercept': B(True,'Добавить свободный член'), 'positive': B(False,'Неотрицательные коэффициенты')}),
 ('Ridge', {'alpha': N(1,0,1000,'Сила L2-регуляризации'),'fit_intercept': B(True,'Добавить свободный член'),'solver': E('auto',['auto','svd','cholesky','lsqr','sparse_cg','sag'],'Метод решения')}),
 ('Lasso', {'alpha': N(.1,.0001,1000,'Сила L1-регуляризации'),'fit_intercept': B(True,'Добавить свободный член'),'max_iter': I(3000,100,10000,'Максимум итераций')}),
 ('ElasticNet', {'alpha': N(.1,.0001,1000,'Сила регуляризации'),'l1_ratio': N(.5,0,1,'Доля L1'),'max_iter': I(3000,100,10000,'Максимум итераций')}),
 ('DecisionTreeRegressor', {'max_depth':DEPTH,'min_samples_split': I(2,2,100,'Минимум объектов для разделения'),'min_samples_leaf':LEAF}),
 ('RandomForestRegressor', {'n_estimators':TREES,'max_depth':DEPTH,'min_samples_split': I(2,2,100,'Минимум для разделения'),'min_samples_leaf':LEAF,'max_features': N(1,.05,1,'Доля признаков'),'bootstrap': B(True,'Обучать на выборках с возвращением')}),
 ('ExtraTreesRegressor', {'n_estimators':TREES,'max_depth':DEPTH,'min_samples_split': I(2,2,100,'Минимум для разделения'),'min_samples_leaf':LEAF,'max_features': N(1,.05,1,'Доля признаков'),'bootstrap': B(False,'Выборки с возвращением')}),
 ('GradientBoostingRegressor', {'n_estimators':TREES,'learning_rate':RATE,'max_depth':DEPTH,'subsample': N(1,.1,1,'Доля обучающих строк')}),
 ('HistGradientBoostingRegressor', {'max_iter': I(60,10,500,'Число итераций'),'learning_rate':RATE,'max_leaf_nodes': I(15,2,100,'Максимум листьев'),'l2_regularization': N(1,0,100,'L2-регуляризация')}),
 ('AdaBoostRegressor', {'n_estimators':TREES,'learning_rate':RATE,'loss': E('linear',['linear','square','exponential'],'Функция потерь')}),
 ('BaggingRegressor', {'n_estimators':TREES,'max_samples': N(1,.1,1,'Доля строк'),'max_features': N(1,.1,1,'Доля признаков'),'bootstrap': B(True,'Выборки с возвращением')}),
 ('KNeighborsRegressor', {'n_neighbors': I(5,1,100,'Количество соседей'),'weights': E('distance',['uniform','distance'],'Вес соседей'),'p': I(2,1,2,'Метрика расстояния')}),
 ('SVR', {'kernel': E('rbf',['linear','poly','rbf','sigmoid'],'Ядро'),'C': N(1,.001,1000,'Сила штрафа'),'epsilon': N(1,0,100,'Допустимая ошибка'),'gamma': E('scale',['scale','auto'],'Коэффициент ядра'),'degree': I(3,1,8,'Степень полинома')}),
 ('MLPRegressor', {'alpha': N(.1,.00001,100,'Регуляризация'),'learning_rate_init': N(.001,.00001,1,'Скорость обучения'),'max_iter': I(200,10,2000,'Максимум итераций')}),
 ('XGBRegressor', {'n_estimators':TREES,'learning_rate':RATE,'max_depth':DEPTH,'subsample': N(1,.1,1,'Доля строк'),'colsample_bytree': N(1,.1,1,'Доля признаков'),'reg_alpha': N(0,0,100,'L1-регуляризация'),'reg_lambda': N(1,0,100,'L2-регуляризация')}),
 ('CatBoostRegressor', {'iterations':TREES,'depth': I(4,1,10,'Глубина дерева'),'learning_rate':RATE,'l2_leaf_reg': N(3,0,100,'L2-регуляризация'),'loss_function': E('RMSE',['RMSE','MAE'],'Функция ошибки'),'random_seed': I(42,0,2147483647,'Начальное значение генератора'),'verbose': B(False,'Выводить ход обучения в журнал'),'one_hot_max_size': I(2,1,255,'Максимум значений для встроенного One-Hot CatBoost')}),
 ('LGBMRegressor', {'n_estimators':TREES,'learning_rate':RATE,'max_depth': I(-1,-1,30,'Максимальная глубина: −1 без ограничения'),'num_leaves': I(15,2,100,'Максимум листьев'),'min_child_samples': I(20,1,1000,'Минимум объектов в листе'),'subsample': N(1,.1,1,'Доля строк'),'colsample_bytree': N(1,.1,1,'Доля признаков'),'reg_alpha': N(0,0,100,'L1-регуляризация'),'reg_lambda': N(0,0,100,'L2-регуляризация'),'random_state': I(42,0,2147483647,'Начальное значение генератора')}),
])


class SelectFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, columns): self.columns=columns
    def fit(self, X, y=None):
        missing=set(self.columns)-set(X.columns)
        if missing: raise ValueError('Недоступные признаки: '+', '.join(sorted(missing)))
        return self
    def transform(self, X): return X[list(self.columns)]


class QuantileClip(TransformerMixin, BaseEstimator):
    def __init__(self, enabled=False): self.enabled=enabled
    def fit(self, X, y=None):
        self.columns_=list(X.select_dtypes(include=np.number).columns)
        if self.enabled and self.columns_:
            self.low_=X[self.columns_].quantile(.01); self.high_=X[self.columns_].quantile(.99)
        return self
    def transform(self, X):
        X=X.copy()
        if self.enabled and self.columns_: X[self.columns_]=X[self.columns_].clip(self.low_,self.high_,axis=1)
        return X


class MissingPreparation(StatisticalPreparation):
    def __init__(self, missing='median', constant=0, iqr=False):
        self.constant=constant
        self.iqr=iqr
        super().__init__(features='expanded', numeric_columns=NUMERIC_COLUMNS, category_set='extended', drop_constant=False, missing=missing, clip_outliers=iqr)
    def _fill_and_expand(self, X):
        if self.missing=='constant': self.fill_values_[:]=self.constant
        return super()._fill_and_expand(X)
    def fit(self, X, y=None):
        if self.missing=='none' and (X[NUMERIC_COLUMNS].isna().any().any() or (X['dominant_channel']=='').any()):
            raise ValueError('Есть пропуски: выберите способ заполнения.')
        result=super().fit(X,y)
        if self.missing=='constant': self.fill_values_[:]=self.constant
        return result
    def transform(self,X):
        if self.missing=='none' and (X[NUMERIC_COLUMNS].isna().any().any() or (X['dominant_channel']=='').any()):
            raise ValueError('Есть пропуски: выберите способ заполнения.')
        return super().transform(X)


def catalog():
    options, unavailable=candidates()
    available={item['name'] for item in options}
    return {'models':[{'name':name,'available':name in available,'parameters':fields,'reason':next((item for item in unavailable if item.startswith(name+':')),None)} for name,fields in SCHEMAS.items()], 'unavailable':unavailable, 'numeric':NUMBERS, 'categorical':OLD_CATEGORIES+NEW_CATEGORIES, 'feature_sets':{'A':NUMBERS,'B':NUMBERS+OLD_CATEGORIES,'C':ALL_FEATURES}}


def build_manual(config):
    if not isinstance(config,dict) or set(config)-{'model','parameters','preprocessing'}: raise ValueError('Некорректные настройки эксперимента.')
    name=config.get('model'); fields=SCHEMAS.get(name) if isinstance(name,str) else None
    if fields is None: raise ValueError('Неизвестная модель.')
    choices,unavailable=candidates(); item=next((i for i in choices if i['name']==name),None)
    if item is None: raise ValueError(next((reason for reason in unavailable if reason.startswith(name+':')), 'Библиотека этой модели недоступна.'))
    params=config.get('parameters',{})
    if not isinstance(params,dict) or set(params)-set(fields): raise ValueError('Некорректные гиперпараметры.')
    normalized={}
    for key,(default,kind,lower,upper,_) in fields.items():
        value=params.get(key,default)
        if kind=='boolean' and not isinstance(value,bool): raise ValueError('Ожидался переключатель: '+key)
        if kind=='enum' and value not in lower: raise ValueError('Недопустимое значение: '+key)
        if kind in ('integer','number'):
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or not lower<=value<=upper or (kind=='integer' and int(value)!=value): raise ValueError(f'{key}: допустимый диапазон {lower}–{upper}.')
            if kind=='integer': value=int(value)
        normalized[key]=value
    if name=='LGBMRegressor' and normalized['max_depth']==0: raise ValueError('max_depth: выберите −1 или положительную глубину.')
    model=clone(item['pipeline'].named_steps['model'])
    inner=model.estimator if isinstance(model,MultiOutputRegressor) else model
    if 'random_state' in inner.get_params(deep=False): inner.set_params(random_state=42)
    if name=='LGBMRegressor': inner.set_params(subsample_freq=1)
    inner.set_params(**normalized)
    prep=config.get('preprocessing',{})
    if not isinstance(prep,dict) or set(prep)-{'scaling','missing','constant','encoding','outliers','feature_set','features','effective_features','categorical_features'}: raise ValueError('Некорректные параметры предобработки.')
    scaling=prep.get('scaling','standard');missing=prep.get('missing','median');encoding=prep.get('encoding','native' if name=='CatBoostRegressor' else 'onehot');outliers=prep.get('outliers','none');feature_set=prep.get('feature_set','C')
    if scaling not in ('none','standard','minmax','robust') or missing not in ('none','mean','median','constant') or encoding not in ('native','onehot','ordinal','drop') or (encoding=='native' and name!='CatBoostRegressor') or outliers not in ('none','quantile','iqr') or feature_set not in ('A','B','C','manual'): raise ValueError('Недопустимая предобработка.')
    constant=prep.get('constant',0)
    if isinstance(constant,bool) or not isinstance(constant,(int,float)) or not np.isfinite(constant) or abs(constant)>1000000: raise ValueError('Некорректная константа.')
    columns={'A':NUMBERS,'B':NUMBERS+OLD_CATEGORIES,'C':ALL_FEATURES}.get(feature_set)
    if feature_set=='manual':
        columns=prep.get('features',[])
        if not isinstance(columns,list) or not columns or any(not isinstance(c,str) for c in columns) or len(columns)!=len(set(columns)) or any(c not in ALL_FEATURES for c in columns): raise ValueError('Выберите допустимые входные признаки.')
    selected_columns=list(columns)
    columns=[c for c in selected_columns if c in NUMBERS] if encoding=='drop' else selected_columns[:]
    if not columns: raise ValueError('После исключения категорий не осталось признаков.')
    categorical_columns=[c for c in columns if c in OLD_CATEGORIES + NEW_CATEGORIES]
    for key,expected in (('effective_features',columns),('categorical_features',categorical_columns)):
        if key in prep and prep[key]!=expected: raise ValueError('Сохранённый набор признаков несовместим с текущими настройками.')
    steps=[]
    if encoding=='native':
        inner.set_params(cat_features=tuple(categorical_columns))
        steps.append(('native_missing',FillMissingCategory()))
        transformer=NativeCategories(categorical_columns,scaling)
    else:
        scaler={'none':'passthrough','standard':StandardScaler(),'minmax':MinMaxScaler(),'robust':RobustScaler()}[scaling]
        transformers=[('numbers',scaler,make_column_selector(dtype_include=np.number))]
        if encoding!='drop':
            encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False) if encoding=='onehot' else OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1)
            transformers.append(('categories',encoder,make_column_selector(dtype_exclude=np.number)))
        transformer=ColumnTransformer(transformers)
    preparation=MissingPreparation(missing=missing,constant=constant,iqr=outliers=='iqr')
    steps.extend([('statistics',preparation),('selection',SelectFeatures(columns)),('clip',QuantileClip(outliers=='quantile')),('preprocessing',transformer),('model',model)])
    pipe=Pipeline(steps)
    return pipe, {'model':name,'parameters':normalized,'preprocessing':{'scaling':scaling,'missing':missing,'constant':constant,'encoding':encoding,'outliers':outliers,'feature_set':feature_set,'features':selected_columns,'effective_features':columns,'categorical_features':categorical_columns}}


def use_splits(frame, splits):
    if splits is None:  # Direct library callers can use the same deterministic splitter.
        return split_dataset(frame)
    return (np.asarray(splits['train'],dtype=int),np.asarray(splits['test'],dtype=int),
            [(np.asarray(fold['train'],dtype=int),np.asarray(fold['validation'],dtype=int)) for fold in splits['cv']])


def run_cv(dataset,config,progress,splits=None):
    pipeline,settings=build_manual(config)
    frame=pd.DataFrame([r for r in dataset['rows'] if all(t in r for t in TARGETS)])
    train,test,folds=use_splits(frame,splits)
    X=frame[FEATURE_COLUMNS].iloc[train]; y=frame[TARGETS].to_numpy(dtype=float)[train]
    predictions=np.empty_like(y); fold_ids=np.empty(len(y),dtype=int)
    start=time.perf_counter(); counts=[]
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        for i,(fitting,validation) in enumerate(folds,1):
            progress(f'Кросс-валидация: фолд {i} из {len(folds)}')
            fitted=clone(pipeline).fit(X.iloc[fitting],y[fitting]);predictions[validation]=fitted.predict(X.iloc[validation]);fold_ids[validation]=i
            counts.append(fitted[:-1].transform(X.iloc[validation[:1]]).shape[1])
    metrics=metric_table(y,predictions)
    warning_messages=list(dict.fromkeys(f'{w.category.__name__}: {w.message}' for w in captured))[:5]
    return {'id':uuid.uuid4().hex,'settings':settings,'seconds':time.perf_counter()-start,'feature_count':counts[-1],'feature_count_range':[min(counts),max(counts)],'warnings':warning_messages,'folds':len(folds),'cv_metrics':metrics,'cv_mae':float(np.mean([x['mae'] for x in metrics])),
            'predictions':[{'row':int(train[i]),'photo_name':str(frame.iloc[train[i]].get('photo_name','')),'fold':int(fold_ids[i]),'actual':y[i].tolist(),'predicted':predictions[i].tolist(),'source':'cv'} for i in range(len(y))]}


def run_test(dataset,result,splits=None):
    pipeline,_=build_manual(result['settings']);frame=pd.DataFrame([r for r in dataset['rows'] if all(t in r for t in TARGETS)])
    train,test,_=use_splits(frame,splits);X=frame[FEATURE_COLUMNS];y=frame[TARGETS].to_numpy(dtype=float)
    with threadpool_limits(limits=1): predicted=clone(pipeline).fit(X.iloc[train],y[train]).predict(X.iloc[test])
    return {'metrics':metric_table(y[test],predicted),'predictions':[{'row':int(test[i]),'photo_name':str(frame.iloc[test[i]].get('photo_name','')),'actual':y[test[i]].tolist(),'predicted':predicted[i].tolist(),'source':'test'} for i in range(len(test))]}
