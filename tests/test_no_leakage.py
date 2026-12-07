"""Every forecasting feature must be known at issue time (11 am local, the day before the target).

The test changes every value that happens *after* the issue time and checks that the
features for the target day do not move. If a feature secretly used future data, it would.
"""
import numpy as np
import pandas as pd

from regress import TZ, build_features


def make_hourly(n_days=30, seed=0):
    idx = pd.date_range("2024-03-01", periods=24 * n_days, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    cols = ["carbon_intensity", "demand_forecast", "net_interchange",
            "ne_temperature_2m", "ne_wind_speed_100m", "ne_shortwave_radiation", "ne_cloud_cover",
            "gen_NUC", "gen_NG", "gen_OIL", "gen_WAT", "gen_WND"]
    return pd.DataFrame(rng.uniform(100, 500, size=(len(idx), len(cols))), index=idx, columns=cols)


def test_target_day_features_ignore_data_after_issue_time():
    df = make_hourly()
    target_day = pd.Timestamp("2024-03-20")
    issue = pd.Timestamp("2024-03-19 11:00").tz_localize(TZ).tz_convert("UTC")

    # Columns that are only known once the hour has happened
    realized = ["carbon_intensity", "net_interchange"] + [c for c in df if c.startswith("gen_")]
    future = df.index > issue
    tampered = df.copy()
    tampered.loc[future, realized] = 9999.0

    original = build_features(df)
    changed = build_features(tampered)

    on_target_day = df.index.tz_convert(TZ).normalize().tz_localize(None) == target_day
    assert on_target_day.sum() == 24
    pd.testing.assert_frame_equal(original[on_target_day], changed[on_target_day])


def test_hour_encoding_wraps_around_midnight():
    df = make_hourly(n_days=2)
    feat = build_features(df)
    pts = feat[["hour_sin", "hour_cos"]].to_numpy()
    local_hour = df.index.tz_convert(TZ).hour
    h23, h0, h12 = (pts[np.flatnonzero(local_hour == h)[0]] for h in (23, 0, 12))
    one_hour = np.linalg.norm(h23 - h0)
    assert one_hour < 0.3 # 11 pm and midnight are next to each other
    assert np.linalg.norm(h12 - h0) > 5 * one_hour # noon is far from midnight
