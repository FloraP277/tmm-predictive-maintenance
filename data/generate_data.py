"""Generate a simulated TMM sensor dataset that matches the dissertation's Table 1.

The original Mupani Mine sensor data is not public, so this script builds a
stand-in with the same shape: 5,000 rows, the four sensor features from
Table 1 (same units, ranges, means and standard deviations), a binary
failure label with about 20% failures, and a few missing values so the
cleaning steps in Chapter 3.7 have something to do.

The link between the sensors and failure is simulated. It is weighted so
that pressure matters most, then vibration, temperature and operating
hours, which is the ranking the dissertation reports (Table 3). Numbers
produced from this data are a reproduction of the method, not of the
original study's results.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Table 1, Dataset summary (dissertation Ch. 4.2.1)
TABLE_1 = {
    "vibration_mm_s": dict(low=0.5, high=50.0, mean=12.4, sd=6.7),
    "temperature_c": dict(low=20.0, high=120.0, mean=65.3, sd=15.2),
    "pressure_bar": dict(low=50.0, high=300.0, mean=180.2, sd=30.5),
    "operation_hours": dict(low=0.0, high=10_000.0, mean=4_550.0, sd=2_300.0),
}
EQUIPMENT_TYPES = ["LHD", "Dump truck", "Drill rig", "Utility vehicle"]
FAILURE_RATE = 0.20          # Ch. 4: about 20% of rows are failures
MISSING_RATE = 0.03          # share of sensor readings blanked out per column


def _bounded_normal(rng, n, low, high, mean, sd):
    x = rng.normal(mean, sd, n)
    return np.clip(x, low, high)


def generate(n_rows: int = 5_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: _bounded_normal(rng, n_rows, **p) for c, p in TABLE_1.items()})
    # vibration in the field is right-skewed, which is why Ch. 3.7.3 log-transforms it
    df["vibration_mm_s"] = np.clip(rng.lognormal(np.log(11.0), 0.5, n_rows), 0.5, 50.0)
    df["equipment_type"] = rng.choice(EQUIPMENT_TYPES, n_rows, p=[0.35, 0.30, 0.20, 0.15])

    z = {c: (df[c] - TABLE_1[c]["mean"]) / TABLE_1[c]["sd"] for c in TABLE_1}
    # simulated risk: pressure deviation (both too high and too low) matters most
    risk = (
        1.6 * np.abs(z["pressure_bar"])
        + 1.25 * z["vibration_mm_s"].clip(lower=0)
        + 0.95 * z["temperature_c"].clip(lower=0)
        + 0.55 * z["operation_hours"]
        + rng.normal(0, 0.55, n_rows)
    )
    threshold = np.quantile(risk, 1 - FAILURE_RATE)
    df["failure"] = (risk > threshold).astype(int)

    for c in TABLE_1:
        mask = rng.random(n_rows) < MISSING_RATE
        df.loc[mask, c] = np.nan
    df.insert(0, "record_id", np.arange(1, n_rows + 1))
    return df.round(2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("tmm_sensor_data.csv"))
    a = ap.parse_args()
    df = generate(a.rows, a.seed)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} rows to {a.out} | failure rate {df['failure'].mean():.1%}")


if __name__ == "__main__":
    main()
