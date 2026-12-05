"""Train and evaluate models for monthly household electricity consumption.

Usage (from the repository root):
    python -m src.train --stage baselines

Stages are added phase by phase; every run is tracked with MLflow (local SQLite store).
Models predict log1p(kWh); all reported metrics are computed back in kWh on households
that were never seen during training (group split).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src import data_prep
from src.features import (CATEGORICAL, GROUP, NUMERIC, TARGET, from_log_target,
                          split_by_household, to_log_target, to_model_frame)

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------ helpers
def load_data(params: dict) -> pd.DataFrame:
    path = ROOT / params["paths"]["processed_csv"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m src.data_prep` first")
    return pd.read_csv(path)


def regression_metrics(y_true_kwh, y_pred_kwh) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true_kwh, y_pred_kwh)),
        "rmse": float(np.sqrt(mean_squared_error(y_true_kwh, y_pred_kwh))),
        "r2": float(r2_score(y_true_kwh, y_pred_kwh)),
    }


def sklearn_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Plain object/float columns so scikit-learn imputers and encoders accept the frame."""
    X = X.copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X


def baseline_preprocessor() -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20))])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])


def baseline_models(seed: int) -> dict[str, Pipeline]:
    return {
        "linear_regression": Pipeline([("prep", baseline_preprocessor()), ("model", LinearRegression())]),
        # a single, deliberately shallow decision tree (allowed only as a baseline)
        "decision_tree": Pipeline([("prep", baseline_preprocessor()),
                                   ("model", DecisionTreeRegressor(max_depth=8, min_samples_leaf=100,
                                                                   random_state=seed))]),
    }


def setup_mlflow(params: dict) -> None:
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment(params["mlflow"]["experiment"])


# ---------------------------------------------------------------------------- baselines
def run_baselines(params: dict) -> dict:
    seed = params["split"]["random_state"]
    df = load_data(params)
    train_df, test_df = split_by_household(df, params["split"]["test_size"], seed)
    X_tr, X_te = sklearn_frame(to_model_frame(train_df)), sklearn_frame(to_model_frame(test_df))
    y_tr_log = to_log_target(train_df[TARGET])
    folds = GroupKFold(n_splits=params["split"]["cv_folds"])
    print(f"train: {len(train_df):,} rows / {train_df[GROUP].nunique():,} households | "
          f"test: {len(test_df):,} rows / {test_df[GROUP].nunique():,} households")

    setup_mlflow(params)
    results = {}
    for name, pipe in baseline_models(seed).items():
        with mlflow.start_run(run_name=name):
            # cross-validated error on the training households (same protocol used for tuning later)
            cv_pred = from_log_target(cross_val_predict(pipe, X_tr, y_tr_log, cv=folds,
                                                        groups=train_df[GROUP]))
            cv = regression_metrics(train_df[TARGET], cv_pred)
            pipe.fit(X_tr, y_tr_log)
            test = regression_metrics(test_df[TARGET], from_log_target(pipe.predict(X_te)))
            mlflow.log_params({"model": name, "stage": "baseline", "n_features": len(NUMERIC) + len(CATEGORICAL),
                               "seed": seed, "target": "log1p(kwh)"})
            mlflow.log_metrics({**{f"cv_{k}": v for k, v in cv.items()},
                                **{f"test_{k}": v for k, v in test.items()}})
        results[name] = {"cv": cv, "test": test}
        print(f"{name:18s} CV MAE {cv['mae']:.1f} | test MAE {test['mae']:.1f}  "
              f"RMSE {test['rmse']:.1f}  R2 {test['r2']:.3f}")
    # reference point: always predicting the training median
    naive = regression_metrics(test_df[TARGET], np.full(len(test_df), train_df[TARGET].median()))
    results["median_predictor"] = {"test": naive}
    print(f"{'median_predictor':18s} test MAE {naive['mae']:.1f}  RMSE {naive['rmse']:.1f}  R2 {naive['r2']:.3f}")
    return results


# ------------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["baselines"], default="baselines")
    args = parser.parse_args()
    params = data_prep.load_params()
    if args.stage == "baselines":
        results = run_baselines(params)
        out = ROOT / "models" / "baseline_metrics.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
