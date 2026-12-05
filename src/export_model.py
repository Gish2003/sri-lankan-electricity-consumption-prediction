"""Export the selected model (see models/metrics.json) as the deployable artifact.

Usage:  python -m src.export_model

Writes models/model.joblib and models/feature_schema.json. The deployed model is the one trained
on the training households only, so the reported held-out metrics describe exactly this artifact.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib

from src import data_prep
from src.features import FEATURES, TARGET, build_schema, split_by_household
from src.train import load_data

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    params = data_prep.load_params()
    metrics = json.loads((ROOT / params["paths"]["metrics"]).read_text(encoding="utf-8"))
    name = metrics["selected_model"]
    if name != "lightgbm":
        raise SystemExit(f"Selected model is {name}; the app currently supports LightGBM only "
                         "(ensemble/CatBoost need extra runtime dependencies).")
    model = joblib.load(ROOT / "models" / "candidates" / f"{name}.joblib")
    train_df, _ = split_by_household(load_data(params), params["split"]["test_size"], params["split"]["random_state"])
    schema = build_schema(train_df)
    schema["meta"] = {
        "model": name, "target": TARGET, "target_transform": "log1p", "features": FEATURES,
        "train_median_kwh": float(train_df[TARGET].median()),
        "train_p10_kwh": float(train_df[TARGET].quantile(0.10)),
        "train_p90_kwh": float(train_df[TARGET].quantile(0.90)),
        "test_mae_kwh": next(r["test_mae"] for r in metrics["table"] if r["model"] == "LightGBM (tuned)"),
    }
    joblib.dump(model, ROOT / params["paths"]["model"], compress=3)
    (ROOT / params["paths"]["schema"]).write_text(json.dumps(schema, indent=2), encoding="utf-8")
    size = (ROOT / params["paths"]["model"]).stat().st_size / 1e6
    print(f"exported {name}: {params['paths']['model']} ({size:.1f} MB) + {params['paths']['schema']}")


if __name__ == "__main__":
    main()
