"""Statistical preprocessing fitted exclusively on the training fold."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

if __package__:
    from .feature_engineering import RGB_NUMERIC, expand_rgb
else:
    from feature_engineering import RGB_NUMERIC, expand_rgb


class StatisticalPreparation(TransformerMixin, BaseEstimator):
    def __init__(self, features="base", missing="median", clip_outliers=False,
                 iqr_multiplier=1.5, drop_constant=True, drop_correlated=False,
                 correlation_threshold=0.95, numeric_columns=None, category_set="old"):
        self.category_set = category_set
        self.numeric_columns = numeric_columns
        self.features = features
        self.missing = missing
        self.clip_outliers = clip_outliers
        self.iqr_multiplier = iqr_multiplier
        self.drop_constant = drop_constant
        self.drop_correlated = drop_correlated
        self.correlation_threshold = correlation_threshold

    def _fill_and_expand(self, X):
        frame = X.copy()
        frame[self.input_numeric_] = frame[self.input_numeric_].fillna(self.fill_values_)
        frame["dominant_channel"] = frame["dominant_channel"].replace("", self.channel_)
        return expand_rgb(frame, additional_categories=self.category_set == "extended") if self.features == "expanded" else frame

    def fit(self, X, y=None):
        self.input_numeric_ = self.numeric_columns if self.numeric_columns is not None else RGB_NUMERIC
        numeric = X[self.input_numeric_]
        self.fill_values_ = (
            numeric.mean() if self.missing == "mean" else numeric.median()
        ).fillna(0)
        modes = X.loc[X["dominant_channel"] != "", "dominant_channel"].mode()
        self.channel_ = modes.iloc[0] if len(modes) else "unknown"
        frame = self._fill_and_expand(X)
        self.numeric_ = list(frame.select_dtypes(include=np.number).columns)
        if self.clip_outliers:
            quartiles = frame[self.numeric_].quantile([0.25, 0.75])
            iqr = quartiles.loc[0.75] - quartiles.loc[0.25]
            # Zero-IQR columns can still contain meaningful rare values.
            self.lower_ = (quartiles.loc[0.25] - self.iqr_multiplier * iqr).where(iqr > 0, -np.inf)
            self.upper_ = (quartiles.loc[0.75] + self.iqr_multiplier * iqr).where(iqr > 0, np.inf)
            frame[self.numeric_] = frame[self.numeric_].clip(self.lower_, self.upper_, axis=1)
        constant = [col for col in self.numeric_ if frame[col].nunique() <= 1] if self.drop_constant else []
        correlations = frame[self.numeric_].corr().abs() if self.drop_correlated else None
        kept = []
        correlated = []
        for column in self.numeric_:
            if column in constant:
                continue
            if self.drop_correlated and any(
                correlations.loc[column, previous] >= self.correlation_threshold for previous in kept
            ):
                correlated.append(column)
            else:
                kept.append(column)
        self.dropped_ = constant + correlated
        self.columns_ = [col for col in frame.columns if col not in self.dropped_]
        self.report_ = {
            "constant": constant, "correlated": correlated,
            "numeric_kept": kept,
            "empty_in_train": list(numeric.columns[numeric.isna().all()]),
        }
        return self

    def transform(self, X):
        frame = self._fill_and_expand(X)
        if self.clip_outliers:
            frame[self.numeric_] = frame[self.numeric_].clip(self.lower_, self.upper_, axis=1)
        return frame[self.columns_]
