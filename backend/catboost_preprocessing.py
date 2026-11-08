"""Fold-fitted, named DataFrames for native CatBoost categorical features."""
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

OLD_CATEGORIES = ['dominant_channel', 'brightness_band', 'contrast_band', 'saturation_band', 'color_bias']
NEW_CATEGORIES = ['channel_order', 'palette_diversity', 'dominant_intensity', 'rgb_balance']
MISSING_CATEGORY = '__missing_category__'


class FillMissingCategory(TransformerMixin, BaseEstimator):
    """Represent an absent source category consistently without fitting on validation data."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = X.copy()
        values = frame['dominant_channel'].astype('object')
        frame['dominant_channel'] = values.where(values.notna() & values.ne(''), MISSING_CATEGORY).astype(str)
        return frame


class NativeCategories(TransformerMixin, BaseEstimator):
    """Scale only numeric columns and retain named string columns for CatBoost."""
    def __init__(self, categorical_columns, scaling='none'):
        self.categorical_columns = categorical_columns
        self.scaling = scaling

    def fit(self, X, y=None):
        self.columns_ = list(X.columns)
        self.categorical_ = list(self.categorical_columns)
        if not set(self.categorical_).issubset(self.columns_):
            raise ValueError('Не найдены выбранные категориальные признаки CatBoost.')
        self.numeric_ = [name for name in self.columns_ if name not in self.categorical_]
        self.scaler_ = {'none': None, 'standard': StandardScaler(), 'minmax': MinMaxScaler(), 'robust': RobustScaler()}[self.scaling]
        if self.scaler_ is not None and self.numeric_:
            self.scaler_.fit(X[self.numeric_].astype(float))
        return self

    def transform(self, X):
        if set(X.columns) != set(self.columns_):
            raise ValueError('Набор признаков CatBoost изменился после обучения.')
        frame = X.loc[:, self.columns_].copy()
        for column in self.categorical_:
            values = frame[column].astype('object')
            frame[column] = values.where(values.notna() & values.ne(''), MISSING_CATEGORY).astype(str)
        if self.numeric_:
            numeric = frame[self.numeric_].astype(float)
            frame[self.numeric_] = self.scaler_.transform(numeric) if self.scaler_ is not None else numeric
        return frame
