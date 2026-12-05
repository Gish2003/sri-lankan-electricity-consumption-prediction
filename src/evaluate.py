"""Evaluate baselines and tuned models on the held-out households and produce report figures.

Usage (after `python -m src.train --stage baselines` and `--stage tune`):
    python -m src.evaluate

Outputs: models/metrics.json, reports/model_comparison.csv, reports/figures/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from src import data_prep  # noqa: E402
from src.features import (TARGET, FEATURES, build_schema, catboost_frame, from_log_target,  # noqa: E402
                          split_by_household, to_log_target, to_model_frame)
from src.train import baseline_models, load_data, regression_metrics, sklearn_frame  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
LABELS = {
    "median_predictor": "Median predictor", "linear_regression": "Linear regression (baseline)",
    "decision_tree": "Decision tree (baseline)", "lightgbm": "LightGBM (tuned)",
    "catboost": "CatBoost (tuned)", "voting_ensemble": "Voting ensemble (LGBM+CatBoost)",
}
TUNED = ["lightgbm", "catboost", "voting_ensemble"]


def predict_kwh(name, model, X_te) -> np.ndarray:
    if name in ("linear_regression", "decision_tree"):
        return from_log_target(model.predict(sklearn_frame(X_te)))
    if name == "catboost":
        return from_log_target(model.predict(catboost_frame(X_te)))
    return from_log_target(model.predict(X_te))  # lightgbm, voting_ensemble


def main() -> None:
    params = data_prep.load_params()
    seed = params["split"]["random_state"]
    df = load_data(params)
    train_df, test_df = split_by_household(df, params["split"]["test_size"], seed)
    schema = build_schema(train_df)
    X_tr, X_te = to_model_frame(train_df, schema), to_model_frame(test_df, schema)
    y_te = test_df[TARGET].to_numpy()

    base = json.loads((ROOT / "models" / "baseline_metrics.json").read_text(encoding="utf-8"))
    tuned = json.loads((ROOT / "models" / "tuning_results.json").read_text(encoding="utf-8"))

    models, preds = {}, {}
    for name, pipe in baseline_models(seed).items():  # cheap to refit, keeps predictions consistent
        models[name] = pipe.fit(sklearn_frame(X_tr), to_log_target(train_df[TARGET]))
    for name in TUNED:
        models[name] = joblib.load(ROOT / "models" / "candidates" / f"{name}.joblib")
    for name, m in models.items():
        preds[name] = predict_kwh(name, m, X_te)

    rows = [{"model": LABELS["median_predictor"], "key": "median_predictor", "cv_mae": np.nan,
             "test_mae": base["median_predictor"]["test"]["mae"], "test_rmse": base["median_predictor"]["test"]["rmse"],
             "test_r2": base["median_predictor"]["test"]["r2"], "cv_r2": np.nan}]
    for name in ["linear_regression", "decision_tree", *TUNED]:
        src = base if name in base else tuned
        t = regression_metrics(y_te, preds[name])  # recomputed here: single source for the table
        rows.append({"model": LABELS[name], "key": name, "cv_mae": src[name]["cv"]["mae"], "cv_r2": src[name]["cv"]["r2"],
                     "test_mae": t["mae"], "test_rmse": t["rmse"], "test_r2": t["r2"]})
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)

    best = min(TUNED, key=lambda k: tuned[k]["cv"]["mae"])  # selection on CV only - never on the test set
    print(table.drop(columns="key").round(3).to_string(index=False))
    print(f"\nSelected model (lowest CV MAE): {best}")

    plot_comparison(table)
    plot_pred_vs_actual(y_te, preds[best], LABELS[best])
    plot_error_by_band(y_te, preds, ["linear_regression", best])
    plot_importance(models["lightgbm"], X_te)

    out = {
        "selected_model": best,
        "selection_rule": "lowest 5-fold grouped CV MAE among tuned models (test set untouched)",
        "n_train_households": int(train_df.household_ID.nunique()), "n_test_households": int(test_df.household_ID.nunique()),
        "n_test_rows": int(len(test_df)),
        "table": table.drop(columns="key").round(4).to_dict(orient="records"),
        "best_params": {k: tuned[k]["best_params"] for k in ("lightgbm", "catboost")},
    }
    (ROOT / "models" / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved models/metrics.json, reports/model_comparison.csv and figures")


# ------------------------------------------------------------------------------- plots
def plot_comparison(table: pd.DataFrame) -> None:
    t = table.iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    ax[0].barh(t["model"], t["test_mae"], color="#4c78a8"); ax[0].set(title="Test MAE (kWh/month) - lower is better")
    ax[1].barh(t["model"], t["test_r2"], color="#59a14f"); ax[1].set(title="Test R² - higher is better")
    for a in ax:
        a.axvline(0, color="grey", lw=0.8)
    plt.tight_layout(); plt.savefig(FIG / "model_comparison.png", dpi=130, bbox_inches="tight"); plt.close()


def plot_pred_vs_actual(y, pred, label) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    ax[0].hexbin(y, pred, gridsize=60, bins="log", cmap="viridis", extent=(0, 600, 0, 600))
    ax[0].plot([0, 600], [0, 600], "r--", lw=1); ax[0].set(xlabel="Actual kWh", ylabel="Predicted kWh", title=f"{label}: predicted vs actual (<=600 kWh)")
    sns.histplot(pred - y, bins=100, ax=ax[1], binrange=(-300, 300)); ax[1].axvline(0, color="r", ls="--")
    ax[1].set(xlabel="Residual (predicted - actual, kWh)", title="Residuals")
    plt.tight_layout(); plt.savefig(FIG / "pred_vs_actual.png", dpi=130, bbox_inches="tight"); plt.close()


def plot_error_by_band(y, preds, keys) -> None:
    bands = pd.cut(y, [0, 50, 100, 200, 400, 5000], labels=["<50", "50-100", "100-200", "200-400", ">400"])
    rec = [{"band": b, "model": LABELS[k], "mae": np.abs(preds[k] - y)[bands == b].mean()} for k in keys for b in bands.categories]
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=pd.DataFrame(rec), x="band", y="mae", hue="model", ax=ax)
    ax.set(xlabel="Actual monthly kWh band", ylabel="MAE (kWh)", title="Error by consumption level (test households)")
    plt.tight_layout(); plt.savefig(FIG / "error_by_band.png", dpi=130, bbox_inches="tight"); plt.close()


def plot_importance(lgbm, X_te: pd.DataFrame, n: int = 3000, top: int = 20) -> None:
    """Global SHAP importance (mean |SHAP|) from LightGBM's exact tree contributions."""
    sample = X_te.sample(min(n, len(X_te)), random_state=0)
    contrib = lgbm.predict(sample, pred_contrib=True)[:, :-1]  # last column is the bias term
    imp = pd.Series(np.abs(contrib).mean(axis=0), index=FEATURES).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(8, 6))
    imp.plot.barh(ax=ax, color="#e15759"); ax.set(xlabel="Mean |SHAP| (effect on log1p(kWh))", title=f"Top {top} features (LightGBM, SHAP)")
    plt.tight_layout(); plt.savefig(FIG / "shap_importance.png", dpi=130, bbox_inches="tight"); plt.close()
    imp.sort_values(ascending=False).round(4).to_csv(ROOT / "reports" / "feature_importance.csv", header=["mean_abs_shap"])


if __name__ == "__main__":
    main()
