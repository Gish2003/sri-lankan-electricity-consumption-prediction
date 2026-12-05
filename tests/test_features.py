import numpy as np
import pandas as pd
import pytest

from src import features as ft


def _toy(n_households=10, months=3):
    rows = []
    for h in range(n_households):
        for m in range(months):
            r = {c: "A" for c in ft.CATEGORICAL}
            r.update({c: 1.0 for c in ft.NUMERIC})
            r.update({"household_ID": f"ID{h}", ft.TARGET: 100.0 + h, "month_of_year": m + 1})
            rows.append(r)
    return pd.DataFrame(rows)


def test_feature_lists_have_no_overlap_or_duplicates():
    assert len(ft.FEATURES) == len(set(ft.FEATURES))
    assert not set(ft.CATEGORICAL) & set(ft.NUMERIC)
    assert ft.TARGET not in ft.FEATURES and "year" not in ft.FEATURES


def test_split_has_no_household_leakage():
    df = _toy(50)
    train, test = ft.split_by_household(df, test_size=0.2, seed=1)
    assert not set(train[ft.GROUP]) & set(test[ft.GROUP])
    assert len(train) + len(test) == len(df)


def test_split_is_reproducible():
    df = _toy(50)
    a, _ = ft.split_by_household(df, 0.2, 7)
    b, _ = ft.split_by_household(df, 0.2, 7)
    assert a[ft.GROUP].tolist() == b[ft.GROUP].tolist()


def test_model_frame_columns_and_dtypes():
    X = ft.to_model_frame(_toy())
    assert list(X.columns) == ft.FEATURES
    assert all(str(X[c].dtype) == "category" for c in ft.CATEGORICAL)
    assert all(X[c].dtype == "float64" for c in ft.NUMERIC)


def test_model_frame_missing_column_raises():
    with pytest.raises(KeyError):
        ft.to_model_frame(_toy().drop(columns=["n_ac"]))


def test_unseen_category_becomes_nan_with_schema():
    schema = ft.build_schema(_toy())
    new = _toy(1, 1)
    new["csc_area"] = "Atlantis"
    X = ft.to_model_frame(new, schema)
    assert X["csc_area"].isna().all()
    assert list(X["csc_area"].cat.categories) == ["A"]


def test_schema_contains_ranges_for_every_numeric_feature():
    schema = ft.build_schema(_toy())
    assert set(schema["numeric"]) == set(ft.NUMERIC)
    assert set(schema["categorical"]) == set(ft.CATEGORICAL)


def test_log_target_roundtrip_and_non_negative():
    y = np.array([0.0, 1.0, 98.0, 1409.0])
    assert np.allclose(ft.from_log_target(ft.to_log_target(y)), y)
    assert (ft.from_log_target(np.array([-5.0])) >= 0).all()
