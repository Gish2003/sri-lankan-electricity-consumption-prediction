import json

import pytest

from src import features as ft
from src import predict as pr


def test_typical_household_prediction_is_plausible():
    kwh = pr.predict_kwh({})
    assert isinstance(kwh, float)
    assert 30 < kwh < 300  # dataset median is ~98 kWh


def test_more_air_conditioners_increase_prediction():
    none = pr.predict_kwh({"n_ac": 0, "ac_hours_per_week": 0})
    two = pr.predict_kwh({"n_ac": 2, "ac_hours_per_week": 60})
    assert two > none


def test_prediction_is_deterministic():
    a = pr.predict_kwh({"n_members": 5}, month=3)
    assert a == pr.predict_kwh({"n_members": 5}, month=3)


def test_year_profile_has_twelve_positive_months():
    prof = pr.predict_year_profile({"n_ac": 1})
    assert list(prof["month"]) == list(range(1, 13))
    assert (prof["kwh"] > 0).all()


def test_feature_contributions_cover_all_features():
    c = pr.feature_contributions({"n_ac": 2})
    assert set(c.index) == set(ft.FEATURES)
    assert c.abs().iloc[0] >= c.abs().iloc[-1]


@pytest.mark.parametrize("bad", [{"not_a_feature": 1}, {"csc_area": "Atlantis"}, {"n_fans": -1}])
def test_invalid_inputs_are_rejected(bad):
    with pytest.raises(ValueError):
        pr.predict_kwh(bad)


@pytest.mark.parametrize("month", [0, 13])
def test_invalid_month_rejected(month):
    with pytest.raises(ValueError):
        pr.predict_kwh({}, month=month)


def test_schema_matches_feature_list_and_defaults_are_valid():
    _, schema = pr.load_artifacts()
    assert schema["meta"]["features"] == ft.FEATURES
    assert set(schema["defaults"]) == set(ft.FEATURES)
    for c in ft.CATEGORICAL:
        assert schema["defaults"][c] in schema["categorical"][c]
    json.dumps(schema)  # serialisable
