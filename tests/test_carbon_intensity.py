"""The target variable: carbon intensity computed from the fuel mix."""
import pandas as pd
import pytest

from build_dataset import EMISSION_FACTORS, carbon_intensity


def test_hand_calculated_example():
    # Half gas, half nuclear: intensity is half the gas emission factor
    fuel = pd.DataFrame({"NG": [1000.0], "NUC": [1000.0]})
    assert carbon_intensity(fuel).iloc[0] == pytest.approx(EMISSION_FACTORS["NG"] / 2)


def test_zero_emission_mix_is_zero():
    fuel = pd.DataFrame({"NUC": [3000.0], "WAT": [500.0], "WND": [200.0]})
    assert carbon_intensity(fuel).iloc[0] == 0


def test_storage_charging_is_not_counted_as_generation():
    # Negative battery output (charging) must be clipped, not subtracted from total generation
    with_charging = pd.DataFrame({"NG": [1000.0], "NUC": [1000.0], "BAT": [-500.0]})
    without = pd.DataFrame({"NG": [1000.0], "NUC": [1000.0], "BAT": [0.0]})
    assert carbon_intensity(with_charging).iloc[0] == pytest.approx(carbon_intensity(without).iloc[0])
