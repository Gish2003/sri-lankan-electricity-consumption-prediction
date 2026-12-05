"""Inference API used by the Streamlit app and the tests.

    from src.predict import predict_kwh, predict_year_profile
    predict_kwh({"n_ac": 1, "n_members": 4}, month=5)

Any feature that is not supplied falls back to the typical-household default stored in
models/feature_schema.json. Only light runtime dependencies are needed (pandas, lightgbm, joblib).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Mapping

import joblib
import pandas as pd

from src.features import CATEGORICAL, FEATURES, NUMERIC, from_log_target, to_model_frame

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"
SCHEMA_PATH = ROOT / "models" / "feature_schema.json"


@lru_cache(maxsize=1)
def load_artifacts():
    """Load (model, schema) once per process."""
    model = joblib.load(MODEL_PATH)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return model, schema


def _row(inputs: Mapping, schema: dict, month: int | None) -> dict:
    unknown = set(inputs) - set(FEATURES)
    if unknown:
        raise ValueError(f"Unknown input(s): {sorted(unknown)}")
    row = {**schema["defaults"], **inputs}
    if month is not None:
        if not 1 <= int(month) <= 12:
            raise ValueError("month must be between 1 and 12")
        row["month_of_year"] = int(month)
    for c in CATEGORICAL:
        if str(row[c]) not in schema["categorical"][c]:
            raise ValueError(f"Invalid value {row[c]!r} for {c}; expected one of {schema['categorical'][c]}")
    for c in NUMERIC:
        if row[c] is not None and not pd.isna(row[c]) and float(row[c]) < 0:
            raise ValueError(f"{c} cannot be negative")
    return row


def predict_kwh(inputs: Mapping, month: int | None = None) -> float:
    """Predicted monthly electricity consumption (kWh) for one household."""
    model, schema = load_artifacts()
    X = to_model_frame(pd.DataFrame([_row(inputs, schema, month)]), schema)
    return float(from_log_target(model.predict(X))[0])


def predict_year_profile(inputs: Mapping) -> pd.DataFrame:
    """Predicted kWh for each calendar month (columns: month, kwh)."""
    model, schema = load_artifacts()
    rows = [_row(inputs, schema, m) for m in range(1, 13)]
    X = to_model_frame(pd.DataFrame(rows), schema)
    return pd.DataFrame({"month": range(1, 13), "kwh": from_log_target(model.predict(X))})


def feature_contributions(inputs: Mapping, month: int | None = None) -> pd.Series:
    """Per-feature contribution to the log-prediction (exact tree SHAP values), largest first."""
    model, schema = load_artifacts()
    X = to_model_frame(pd.DataFrame([_row(inputs, schema, month)]), schema)
    contrib = model.predict(X, pred_contrib=True)[0][:-1]
    s = pd.Series(contrib, index=FEATURES)
    return s.reindex(s.abs().sort_values(ascending=False).index)
