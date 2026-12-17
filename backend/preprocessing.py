"""Statistical preprocessing fitted exclusively on the training subset."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

RGB_DERIVED = ['red_share', 'blue_share', 'channel_spread', 'warm_cool_gap', 'extreme_pixel_ratio']


def make_scaler(name):
    """Share scaler construction across numeric and native-category pipelines."""
    if name == 'none':
        return 'passthrough'
    scalers = {'standard': StandardScaler, 'minmax': MinMaxScaler, 'robust': RobustScaler}
    return scalers[name]()


class StatisticalPreparation(TransformerMixin, BaseEstimator):
    def __init__(self, numeric_columns, missing="median", clip_outliers=False, category_set="raw", constant=0):
        self.constant = constant
        self.category_set = category_set
        self.numeric_columns = numeric_columns
        self.missing = missing
        self.clip_outliers = clip_outliers

    def _fill_and_expand(self, X):
        if self.missing == 'none' and (X.isna().any().any() or ('dominant_channel' in X and (X['dominant_channel'] == '').any())):
            raise ValueError('Есть пропуски: выберите способ заполнения.')
        numeric = X[self.numeric_columns].fillna(self.fill_values_)
        other = X.drop(columns=self.numeric_columns)
        frame = pd.concat([numeric, other], axis=1).reindex(columns=X.columns).copy()
        if 'dominant_channel' in frame:
            frame['dominant_channel'] = frame['dominant_channel'].replace('', self.channel_)
        if self.category_set == 'raw':
            return frame
        return expand_rgb(frame)

    def fit(self, X, y=None):
        numeric = X[self.numeric_columns]
        self.fill_values_ = (
            numeric.mean() if self.missing == "mean" else numeric.median()
        ).fillna(0)
        if self.missing == 'constant':
            self.fill_values_[:] = self.constant
        modes = X.loc[X["dominant_channel"] != "", "dominant_channel"].mode() if 'dominant_channel' in X else []
        self.channel_ = modes.iloc[0] if len(modes) else "unknown"
        frame = self._fill_and_expand(X)
        if self.clip_outliers:
            self.numeric_ = list(frame.select_dtypes(include=np.number).columns)
            if self.clip_outliers == 'quantile':
                self.lower_ = frame[self.numeric_].quantile(.01)
                self.upper_ = frame[self.numeric_].quantile(.99)
            else:
                quartiles = frame[self.numeric_].quantile([0.25, 0.75])
                iqr = quartiles.loc[0.75] - quartiles.loc[0.25]
                # Zero-IQR columns can still contain meaningful rare values.
                self.lower_ = (quartiles.loc[0.25] - 1.5 * iqr).where(iqr > 0, -np.inf)
                self.upper_ = (quartiles.loc[0.75] + 1.5 * iqr).where(iqr > 0, np.inf)
        self.columns_ = list(frame.columns)
        return self

    def transform(self, X):
        frame = self._fill_and_expand(X)
        if self.clip_outliers:
            frame[self.numeric_] = frame[self.numeric_].clip(self.lower_, self.upper_, axis=1)
        return frame[self.columns_]


def expand_rgb(frame: pd.DataFrame) -> pd.DataFrame:
    """Use only values from the current row and fixed RGB thresholds."""
    r, g, b = (frame[column] for column in ("mean_r", "mean_g", "mean_b"))
    rgb = frame[["mean_r", "mean_g", "mean_b"]]
    total = (r + g + b).replace(0, 1)
    spread = rgb.max(axis=1) - rgb.min(axis=1)
    expanded = frame.assign(
        red_share=r / total,
        blue_share=b / total,
        channel_spread=spread,
        warm_cool_gap=r - b,
        extreme_pixel_ratio=frame["dark_pixel_ratio"] + frame["bright_pixel_ratio"],
        brightness_band=_band(frame["brightness"], 85, 170),
        contrast_band=_band(frame["contrast"], 25, 60),
        saturation_band=_band(frame["saturation"], 0.25, 0.60),
        color_bias=np.select([r - b > 12, b - r > 12], ["warm", "cool"], default="neutral"),
    )
    # Ties within 3/255 are deliberately grouped instead of arbitrary ordering.
    values = rgb.to_numpy()
    order = np.argsort(-values, axis=1, kind='stable')
    sorted_values = np.take_along_axis(values, order, axis=1)
    ties = ((sorted_values[:, 0] - sorted_values[:, 1] <= 3) |
            (sorted_values[:, 1] - sorted_values[:, 2] <= 3))
    names = np.array(['R', 'G', 'B'])
    channel_order = np.array(['>'.join(names[indices]) for indices in order])
    return expanded.assign(
        channel_order=np.where(ties, 'tie', channel_order),
        palette_diversity=_band(frame['palette_entropy'], 1/3, 2/3),
        dominant_intensity=np.select([frame['dominant_color_share'] < .2, frame['dominant_color_share'] > .5], ['weak', 'strong'], default='moderate'),
        rgb_balance=np.select([spread <= 12, (sorted_values[:, 0] - sorted_values[:, 1]) <= 3],
                              ['balanced', 'mixed'], default=frame['dominant_channel'].astype(str) + '-dominant'),
    )


def _band(values: pd.Series, low: float, high: float) -> np.ndarray:
    return np.select([values < low, values > high], ["low", "high"], default="medium")


CORE_CATEGORIES = ['dominant_channel', 'brightness_band', 'contrast_band', 'saturation_band', 'color_bias']


EXTENDED_CATEGORIES = ['channel_order', 'palette_diversity', 'dominant_intensity', 'rgb_balance']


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
        self.scaler_ = None if self.scaling == 'none' else make_scaler(self.scaling)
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
