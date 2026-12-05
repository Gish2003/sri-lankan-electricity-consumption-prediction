"""Single source of truth for model features.

Used by training (src/train.py), evaluation and the Streamlit app, so the app can never
feed the model a different column set/order/dtype than it was trained on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "kwh"
GROUP = "household_ID"

CATEGORICAL = [
    "csc_area", "house_type", "socio_economic_class", "owns_house", "has_business",
    "house_built_period", "has_solar", "has_backup_generator", "water_heating",
    "cooks_with_grid_electricity", "cooks_with_gas",
]
NUMERIC = [
    "floor_area_sqft", "n_members", "monthly_expenditure_lkr", "n_electricity_meters",
    "n_refrigerator", "n_washing_machine", "n_geyser", "n_electric_oven", "n_microwave",
    "n_water_pump", "n_iron", "n_rice_cooker", "n_tv", "n_laptop", "n_computer", "n_kettle",
    "n_cctv", "n_router", "n_appliances_total", "n_ac", "ac_hours_per_week", "n_fans",
    "n_bulbs", "n_children", "n_elderly", "avg_hours_home_per_week", "month_of_year",
]
# `year` is deliberately excluded: the data covers only 2022-2024 and trees cannot extrapolate.
FEATURES = CATEGORICAL + NUMERIC


def split_by_household(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Return (train_df, test_df) with no household appearing in both."""
    from sklearn.model_selection import GroupShuffleSplit

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(df, groups=df[GROUP]))
    return df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)


def build_schema(train_df: pd.DataFrame) -> dict:
    """Describe the feature space from the training data (stored next to the model)."""
    schema = {
        "categorical": {c: sorted(train_df[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL},
        "numeric": {},
    }
    for c in NUMERIC:
        s = train_df[c]
        schema["numeric"][c] = {
            "min": float(s.min()), "max": float(s.max()),
            "median": float(s.median()), "p99": float(s.quantile(0.99)),
        }
    # typical household: median for numeric features, most frequent value for categorical ones
    schema["defaults"] = {
        **{c: schema["numeric"][c]["median"] for c in NUMERIC},
        **{c: str(train_df[c].mode(dropna=True).iloc[0]) for c in CATEGORICAL},
    }
    return schema


def to_model_frame(df: pd.DataFrame, schema: dict | None = None) -> pd.DataFrame:
    """Select the feature columns in canonical order with consistent dtypes.

    Categoricals become pandas ``category`` (with the training categories when a schema is
    given, so unseen values turn into NaN rather than breaking the model).
    Missing numeric columns raise a clear error.
    """
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise KeyError(f"Missing feature columns: {missing}")
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        cats = schema["categorical"][c] if schema else None
        s = X[c].astype("string")
        if cats is not None:
            s = s.where(s.isin(cats), pd.NA)  # unseen values -> missing, handled natively by the models
        X[c] = pd.Categorical(s, categories=cats)
    for c in NUMERIC:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype("float64")
    return X


def to_log_target(y: pd.Series | np.ndarray) -> np.ndarray:
    return np.log1p(np.asarray(y, dtype="float64"))


def from_log_target(y_log: np.ndarray) -> np.ndarray:
    return np.clip(np.expm1(np.clip(np.asarray(y_log, dtype="float64"), None, 8.0)), 0, None)  # cap ~2,980 kWh


def catboost_frame(X: pd.DataFrame) -> pd.DataFrame:
    """CatBoost wants categorical columns as plain strings (no NaN)."""
    X = X.copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype(object).where(X[c].notna(), "missing").astype(str)
    return X
