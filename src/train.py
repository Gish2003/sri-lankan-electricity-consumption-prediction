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

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src import data_prep
from src.ensemble import AverageEnsemble
from src.features import (CATEGORICAL, GROUP, NUMERIC, TARGET, build_schema, catboost_frame, from_log_target,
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


# ------------------------------------------------------------------- tuned ensemble models
def make_lightgbm(p: dict, seed: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(bagging_freq=1, random_state=seed, verbose=-1, **p)


def make_catboost(p: dict, seed: int) -> CatBoostRegressor:
    return CatBoostRegressor(cat_features=CATEGORICAL, random_seed=seed,
                             verbose=0, allow_writing_files=False, **p)


def suggest_lightgbm(trial: optuna.Trial) -> dict:
    return {
        "objective": trial.suggest_categorical("objective", ["regression", "huber"]),
        "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 4, 63),
        # each household contributes ~24 identical-feature rows, so large leaves avoid memorising households
        "min_child_samples": trial.suggest_int("min_child_samples", 50, 1000, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        "cat_smooth": trial.suggest_float("cat_smooth", 5.0, 50.0),
    }


def suggest_catboost(trial: optuna.Trial) -> dict:
    return {
        "loss_function": "RMSE",  # Huber diverged (infinite predictions) in a first trial
        "iterations": trial.suggest_int("iterations", 200, 600, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
        "depth": trial.suggest_int("depth", 4, 6),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.5, 3.0),
    }


MODEL_SPECS = {
    "lightgbm": {"suggest": suggest_lightgbm, "make": make_lightgbm, "frame": lambda X: X},
    "catboost": {"suggest": suggest_catboost, "make": make_catboost, "frame": catboost_frame},
}


def cv_mae_kwh(make, params, X, y_log, y_kwh, groups, n_folds, seed) -> tuple[float, np.ndarray]:
    """Grouped K-fold CV; returns (MAE in kWh, out-of-fold kWh predictions)."""
    oof = np.zeros(len(X))
    for tr_idx, va_idx in GroupKFold(n_splits=n_folds).split(X, groups=groups):
        model = make(params, seed).fit(X.iloc[tr_idx], y_log[tr_idx])
        oof[va_idx] = from_log_target(model.predict(X.iloc[va_idx]))
    return float(mean_absolute_error(y_kwh, oof)), oof


def tune_model(name: str, X, y_log, y_kwh, groups, n_trials: int, n_folds: int, seed: int):
    spec = MODEL_SPECS[name]
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        mae, _ = cv_mae_kwh(spec["make"], spec["suggest"](trial), X, y_log, y_kwh, groups, n_folds, seed)
        return mae

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed),
                                study_name=f"{name}-tuning")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False,
                   callbacks=[lambda st, tr: print(f"  [{name}] trial {tr.number + 1}/{n_trials} "
                                                   f"MAE {tr.value:.2f} (best {st.best_value:.2f})", flush=True)])
    return study


def run_tuning(params: dict, models: list[str]) -> dict:
    seed, folds = params["split"]["random_state"], params["split"]["cv_folds"]
    df = load_data(params)
    train_df, test_df = split_by_household(df, params["split"]["test_size"], seed)
    schema = build_schema(train_df)
    X_tr, X_te = to_model_frame(train_df, schema), to_model_frame(test_df, schema)
    y_log, y_kwh, groups = to_log_target(train_df[TARGET]), train_df[TARGET].to_numpy(), train_df[GROUP]
    setup_mlflow(params)
    cand_dir = ROOT / "models" / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    results, fitted, oofs = {}, {}, {}
    for name in models:
        spec = MODEL_SPECS[name]
        n_trials = params["tuning"]["n_trials"] if name == "lightgbm" else params["tuning"]["n_trials_catboost"]
        tune_folds = folds if name == "lightgbm" else params["tuning"]["catboost_tune_folds"]
        Xtr_m, Xte_m = spec["frame"](X_tr), spec["frame"](X_te)
        print(f"Tuning {name}: {n_trials} trials, {tune_folds}-fold grouped CV")
        study = tune_model(name, Xtr_m, y_log, y_kwh, groups, n_trials, tune_folds, seed)
        best = study.best_params
        with mlflow.start_run(run_name=f"{name}_tuned"):
            # re-score the best configuration with the common 5-fold protocol (comparable to baselines)
            cv_mae, oof = cv_mae_kwh(spec["make"], best, Xtr_m, y_log, y_kwh, groups, folds, seed)
            cv = regression_metrics(y_kwh, oof)
            model = spec["make"](best, seed).fit(Xtr_m, y_log)
            test = regression_metrics(test_df[TARGET], from_log_target(model.predict(Xte_m)))
            mlflow.log_params({"model": name, "stage": "tuned", "n_trials": n_trials, "tune_folds": tune_folds,
                               "seed": seed, **{f"hp_{k}": v for k, v in best.items()}})
            mlflow.log_metrics({**{f"cv_{k}": v for k, v in cv.items()}, **{f"test_{k}": v for k, v in test.items()}})
        fitted[name], oofs[name] = model, oof
        joblib.dump(model, cand_dir / f"{name}.joblib", compress=3)
        study.trials_dataframe().to_csv(ROOT / "reports" / f"tuning_trials_{name}.csv", index=False)
        results[name] = {"best_params": best, "n_trials": n_trials, "tune_folds": tune_folds,
                         "cv": cv, "test": test}
        print(f"{name:10s} CV MAE {cv['mae']:.1f} | test MAE {test['mae']:.1f}  RMSE {test['rmse']:.1f}  R2 {test['r2']:.3f}")
    if {"lightgbm", "catboost"} <= set(fitted):
        results["voting_ensemble"] = run_ensemble(params, fitted, oofs, X_tr, X_te, y_kwh, test_df, cand_dir)
    return results


def run_ensemble(params, fitted, oofs, X_tr, X_te, y_kwh, test_df, cand_dir) -> dict:
    """Equal-weight average of tuned LightGBM + CatBoost (voting ensemble)."""
    ens = AverageEnsemble([("lightgbm", fitted["lightgbm"]), ("catboost", fitted["catboost"])])
    # out-of-fold ensemble prediction: average in log space, like AverageEnsemble.predict
    oof = from_log_target(np.mean([to_log_target(oofs["lightgbm"]), to_log_target(oofs["catboost"])], axis=0))
    cv = regression_metrics(y_kwh, oof)
    test = regression_metrics(test_df[TARGET], from_log_target(ens.predict(X_te)))
    with mlflow.start_run(run_name="voting_ensemble"):
        mlflow.log_params({"model": "voting_ensemble", "stage": "tuned", "members": "lightgbm+catboost"})
        mlflow.log_metrics({**{f"cv_{k}": v for k, v in cv.items()}, **{f"test_{k}": v for k, v in test.items()}})
    joblib.dump(ens, cand_dir / "voting_ensemble.joblib", compress=3)
    print(f"{'voting_ensemble':10s} CV MAE {cv['mae']:.1f} | test MAE {test['mae']:.1f}  RMSE {test['rmse']:.1f}  R2 {test['r2']:.3f}")
    return {"members": ["lightgbm", "catboost"], "cv": cv, "test": test}


# ------------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["baselines", "tune"], default="baselines")
    parser.add_argument("--models", nargs="+", choices=list(MODEL_SPECS), default=list(MODEL_SPECS))
    args = parser.parse_args()
    params = data_prep.load_params()
    if args.stage == "baselines":
        results = run_baselines(params)
        out = ROOT / "models" / "baseline_metrics.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"saved {out.relative_to(ROOT)}")
    elif args.stage == "tune":
        results = run_tuning(params, args.models)
        out = ROOT / "models" / "tuning_results.json"
        existing = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        out.write_text(json.dumps({**existing, **results}, indent=2), encoding="utf-8")
        print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
