"""Sanity checks on the committed dataset (skipped if it has not been built)."""
from pathlib import Path

import pandas as pd
import pytest

HOURLY = Path(__file__).resolve().parent.parent / "data" / "processed" / "hourly.csv"


@pytest.fixture(scope="module")
def df():
    if not HOURLY.exists():
        pytest.skip("data/processed/hourly.csv not built")
    return pd.read_csv(HOURLY, parse_dates=["period_utc"], index_col="period_utc")


def test_hourly_index_is_complete_and_unique(df):
    assert df.index.is_unique
    assert df.index.is_monotonic_increasing
    gaps = df.index.to_series().diff().dropna()
    assert (gaps == pd.Timedelta(hours=1)).all()


def test_carbon_intensity_is_physically_plausible(df):
    ci = df["carbon_intensity"].dropna()
    assert ci.between(0, 1100).all() # no grid exceeds pure coal (~1,000 g/kWh)
    assert df["carbon_intensity"].isna().mean() < 0.01


def test_demand_peaks_in_the_evening_local_time(df):
    # Guards against timezone mistakes as New England demand peaks around 5-9 pm Eastern
    local_hour = df.index.tz_convert("America/New_York").hour
    peak = df.groupby(local_hour)["demand"].mean().idxmax()
    assert 16 <= peak <= 21
