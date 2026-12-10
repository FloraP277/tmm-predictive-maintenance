import numpy as np
import pandas as pd
import pytest

from data.generate_data import TABLE_1, generate
from src.features import SENSORS, OutlierFlags, SensorImputer, build_preprocessor, split_xy


@pytest.fixture(scope="module")
def df():
    return generate(n_rows=2_000, seed=7)


def test_generated_data_matches_table_1(df):
    assert df["failure"].mean() == pytest.approx(0.20, abs=0.01)
    for col, spec in TABLE_1.items():
        s = df[col].dropna()
        assert s.min() >= spec["low"] and s.max() <= spec["high"]
    # temperature, pressure and hours follow Table 1's mean closely
    for col in ["temperature_c", "pressure_bar", "operation_hours"]:
        assert df[col].mean() == pytest.approx(TABLE_1[col]["mean"], rel=0.05)


def test_generated_data_has_missing_values_to_clean(df):
    assert df[SENSORS].isna().sum().sum() > 0


def test_imputer_leaves_no_missing_values(df):
    out = SensorImputer().fit(df[SENSORS]).transform(df[SENSORS])
    assert not out.isna().any().any()
    assert list(out.columns) == SENSORS


def test_heavily_missing_rows_use_knn_not_median():
    train = pd.DataFrame(
        {
            "vibration_mm_s": [5, 6, 7, 40, 41, 42],
            "temperature_c": [50, 51, 52, 100, 101, 102],
            "pressure_bar": [150, 151, 152, 280, 281, 282],
            "operation_hours": [1000, 1100, 1200, 9000, 9100, 9200],
        },
        dtype=float,
    )
    row = pd.DataFrame([{"vibration_mm_s": 41, "temperature_c": np.nan, "pressure_bar": np.nan, "operation_hours": 9050}])
    out = SensorImputer(n_neighbors=2).fit(train).transform(row)
    # neighbours are the high-load machines, so the filled values should be high too
    assert out.loc[0, "temperature_c"] > 90
    assert out.loc[0, "pressure_bar"] > 250


def test_outlier_flags_keep_rows_and_flag_extremes():
    train = pd.DataFrame({c: np.linspace(10, 20, 50) for c in SENSORS})
    test = pd.DataFrame([{c: 15.0 for c in SENSORS}, {**{c: 15.0 for c in SENSORS}, "pressure_bar": 500.0}])
    flags = OutlierFlags().fit(train).transform(test)
    assert len(flags) == 2
    assert flags["any_outlier"].tolist() == [0, 1]


def test_preprocessor_output_is_numeric_and_complete(df):
    X, _ = split_xy(df)
    Xt = build_preprocessor().fit_transform(X)
    assert Xt.shape[0] == len(df)
    assert np.isfinite(np.asarray(Xt, dtype=float)).all()
    # 4 sensors + outlier flag + one column per equipment type
    assert Xt.shape[1] == 4 + 1 + df["equipment_type"].nunique()
