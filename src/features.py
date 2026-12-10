"""Cleaning and feature engineering, following dissertation Chapter 3.7.

Every step is fitted on training data only (inside a scikit-learn pipeline),
so nothing about the test set leaks into training.

Steps, with the section of the dissertation each one comes from:
  3.7.1  Missing values  - median imputation for sensors, KNN imputation where a
                           record is missing several readings, mode for categories
  3.7.3  Transformations - log(X + 1) on vibration, Box-Cox on pressure (always positive)
  3.7.4  Encoding        - one-hot encoding of equipment type
  3.7.6  Outliers        - IQR and |z| > 3 checks; Chapter 4.3.2 keeps outliers, so
                           they are flagged, not deleted
  3.7.2  Scaling         - z-score normalisation of the continuous features
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PowerTransformer, StandardScaler

SENSORS = ["vibration_mm_s", "temperature_c", "pressure_bar", "operation_hours"]
CATEGORICAL = ["equipment_type"]
TARGET = "failure"


class SensorImputer(BaseEstimator, TransformerMixin):
    """Median imputation, but KNN imputation for rows missing two or more readings."""

    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X = pd.DataFrame(X, columns=SENSORS)
        self.median_ = SimpleImputer(strategy="median").fit(X)
        self.knn_ = KNNImputer(n_neighbors=self.n_neighbors).fit(X)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=SENSORS)
        heavy = X.isna().sum(axis=1) >= 2
        out = pd.DataFrame(self.median_.transform(X), columns=SENSORS, index=X.index)
        if heavy.any():
            out.loc[heavy] = self.knn_.transform(X.loc[heavy])
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(SENSORS)


class OutlierFlags(BaseEstimator, TransformerMixin):
    """Adds one 0/1 column: does the row have any reading outside 1.5 x IQR or |z| > 3?

    Bounds are learned from the training data. Outlying readings are kept (Ch. 4.3.2).
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X, columns=SENSORS)
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        iqr = q3 - q1
        self.low_, self.high_ = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        self.mean_, self.sd_ = X.mean(), X.std(ddof=0)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=SENSORS)
        iqr_out = (X.lt(self.low_) | X.gt(self.high_)).any(axis=1)
        z_out = ((X - self.mean_) / self.sd_).abs().gt(3).any(axis=1)
        return (iqr_out | z_out).astype(int).to_frame("any_outlier")

    def get_feature_names_out(self, input_features=None):
        return np.array(["any_outlier"])


def _continuous_branch() -> Pipeline:
    transforms = ColumnTransformer(
        [
            ("log_vibration", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), ["vibration_mm_s"]),
            ("boxcox_pressure", PowerTransformer(method="box-cox", standardize=False), ["pressure_bar"]),
            ("as_is", "passthrough", ["temperature_c", "operation_hours"]),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("transform", transforms), ("scale", StandardScaler())])


def build_preprocessor_steps() -> list:
    """Imputation first, then transformed+scaled sensors, outlier flag and one-hot equipment type.

    Returned as a list of (name, step) pairs so it can sit inside an imbalanced-learn
    pipeline next to SMOTE (which does not accept nested pipelines).
    """
    impute = ColumnTransformer(
        [
            ("sensors", SensorImputer(), SENSORS),
            ("cats", SimpleImputer(strategy="most_frequent"), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    features = ColumnTransformer(
        [
            ("sensors", _continuous_branch(), SENSORS),
            ("outlier", OutlierFlags(), SENSORS),
            ("equipment", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )
    return [("impute", impute), ("features", features)]


def build_preprocessor() -> Pipeline:
    return Pipeline(build_preprocessor_steps())


def split_xy(df: pd.DataFrame):
    return df[SENSORS + CATEGORICAL], df[TARGET].astype(int)
