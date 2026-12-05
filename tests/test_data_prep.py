from pathlib import Path

import pandas as pd
import pytest

from src import data_prep as dp

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed" / "household_monthly.csv"


def _monthly(values):
    return pd.DataFrame({
        "household_ID": [f"ID{i}" for i in range(len(values))],
        "month": ["2023-01-31"] * len(values),
        "consumption": values,
    })


# ------------------------------------------------------------ clean_target (synthetic)
def test_thousands_separator_is_parsed():
    out = dp.clean_target(_monthly(["1,159", "100"]), cap_quantile=1.0)
    assert sorted(out["kwh"]) == [100.0, 1159.0]


def test_missing_zero_and_negative_rows_dropped():
    out = dp.clean_target(_monthly(["50", None, "0", "-5", "70"]), cap_quantile=1.0)
    assert sorted(out["kwh"]) == [50.0, 70.0]


def test_zeros_kept_when_requested():
    out = dp.clean_target(_monthly(["0", "70"]), cap_quantile=1.0, drop_zeros=False)
    assert 0.0 in out["kwh"].values


def test_cap_limits_extreme_values():
    vals = [str(v) for v in range(1, 1001)] + ["100000"]
    out = dp.clean_target(_monthly(vals), cap_quantile=0.99)
    assert out["kwh"].max() < 100000


def test_duplicate_household_month_removed():
    df = pd.concat([_monthly(["10"]), _monthly(["10"])], ignore_index=True)
    assert len(dp.clean_target(df, cap_quantile=1.0)) == 1


# ----------------------------------------------------------- feature builders (synthetic)
def test_water_heating_categories():
    assert dp._water_heating("None, we do not use hot water for bathing") == "none"
    assert dp._water_heating("in-built water heating system powered solely by the grid supply.") == "grid"
    assert dp._water_heating("powered both by solar and the grid supply.") == "solar_and_grid"


def test_appliance_counts():
    a = pd.DataFrame({
        "household_ID": ["A", "A", "A", "B"],
        "appliance_type": ["Refrigerator", "Refrigerator", "TV", "TV"],
    })
    out = dp.appliance_features(a).set_index("household_ID")
    assert out.loc["A", "n_refrigerator"] == 2
    assert out.loc["B", "n_refrigerator"] == 0
    assert out.loc["A", "n_appliances_total"] == 3


def test_demographic_aggregation():
    d = pd.DataFrame({
        "household_ID": ["A", "A", "A"],
        "age": [5, 40, 70],
        "no_of_hours_stayed_at_home_during_last_week": [100.0, 120.0, 140.0],
    })
    out = dp.demographic_features(d).iloc[0]
    assert (out["n_children"], out["n_elderly"], out["avg_hours_home_per_week"]) == (1, 1, 120.0)


def test_roster_counts_and_ac_hours():
    ac = pd.DataFrame({"household_ID": ["A", "A"],
                       "no_of_hours_ac_was_on_during_daytime_last_week": [1.0, 2.0],
                       "no_of_hours_ac_was_on_during_night_last_week": [10.0, None]})
    fan = pd.DataFrame({"household_ID": ["A", "B", "B"]})
    light = pd.DataFrame({"household_ID": ["B"]})
    out = dp.roster_features(ac, fan, light).set_index("household_ID")
    assert out.loc["A", "n_ac"] == 2 and out.loc["A", "ac_hours_per_week"] == 13.0
    assert out.loc["B", "n_fans"] == 2


# --------------------------------------------- processed dataset (needs data_prep to have run)
needs_processed = pytest.mark.skipif(not PROCESSED.exists(), reason="processed dataset not generated")


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(PROCESSED)

@needs_processed
def test_no_duplicate_household_months(df):
    assert not df.duplicated(["household_ID", "month"]).any()

@needs_processed
def test_target_positive_and_no_missing(df):
    assert df["kwh"].notna().all() and (df["kwh"] > 0).all()

@needs_processed
def test_required_columns_present(df):
    required = {"household_ID", "month", "kwh", "csc_area", "n_members", "socio_economic_class",
                "n_ac", "n_fans", "n_bulbs", "month_of_year", "year"}
    assert required <= set(df.columns)

@needs_processed
def test_calendar_features_valid(df):
    assert df["month_of_year"].between(1, 12).all()

@needs_processed
def test_counts_non_negative(df):
    assert (df[["n_ac", "n_fans", "n_bulbs", "n_appliances_total"]] >= 0).all().all()
