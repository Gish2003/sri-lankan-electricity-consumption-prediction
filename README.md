# Sri Lankan Household Electricity Consumption Prediction

[![CI](https://github.com/Gish2003/sri-lankan-electricity-consumption-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Gish2003/sri-lankan-electricity-consumption-prediction/actions/workflows/ci.yml)
[![Open the app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://lanka-electricity-predictor.streamlit.app/)

CM3720 Machine Learning continuous assessment. The project predicts a household's **monthly electricity
consumption (kWh)** from simple facts about the home (area, family size, appliances, ACs, ...) using the
Sri Lankan **RECON-SL** dataset (LECO customers). A tuned LightGBM model is served through a public Streamlit app.

| | |
|---|---|
| **Live app** | https://lanka-electricity-predictor.streamlit.app/ |
| **Source dataset** | RECON-SL, LIRNEasia / LECO, CC BY 4.0 - DOI [10.21227/n1dk-q860](https://doi.org/10.21227/n1dk-q860) - [IEEE DataPort page](https://ieee-dataport.org/open-access/residential-electricity-consumption-dataset-sri-lanka-recon-sl) |
| **Published processed dataset** | [Kaggle](https://www.kaggle.com/datasets/deepdivas/recon-sl-house-electricity-consumptionprocessed) (data card: [DATA_CARD.md](DATA_CARD.md)) |
| **Report** | [docs/report.md](docs/report.md) |
| **Slides outline** | [docs/slides_outline.md](docs/slides_outline.md) |

## Results (households never seen in training)

| Model | CV MAE (kWh) | Test MAE (kWh) | Test RMSE | Test R² |
|---|---|---|---|---|
| Median predictor | - | 66.0 | 118.9 | -0.05 |
| Linear regression (baseline) | 53.8 | 49.2 | **86.0** | **0.45** |
| Decision tree (baseline) | 57.8 | 56.7 | 105.6 | 0.17 |
| CatBoost (tuned) | 51.2 | 49.2 | 92.5 | 0.36 |
| Voting ensemble (LightGBM + CatBoost) | 50.4 | 48.6 | 92.1 | 0.37 |
| **LightGBM (tuned) - deployed** | **50.2** | **48.4** | 92.1 | 0.37 |

The model was selected on cross-validated MAE only. LightGBM wins on MAE, but linear regression is better on RMSE and R^2,
because a few very heavy users dominate those metrics. See the limitations in the report.

## Repository layout
```
app.py                  Streamlit app (entry point for deployment)
src/data_prep.py        raw RECON-SL CSVs -> data/processed/household_monthly.csv
src/features.py         shared feature definitions, household-grouped split, schema
src/train.py            baselines, Optuna tuning (LightGBM, CatBoost), voting ensemble, MLflow logging
src/evaluate.py         comparison table, plots, SHAP importance, model selection
src/export_model.py     writes models/model.joblib + models/feature_schema.json
src/predict.py          inference API used by the app and tests
tests/                  pytest suite (data prep, features, inference, app)
notebooks/01_eda.ipynb  exploratory analysis
models/                 deployed model, schema, metrics
reports/                comparison tables and figures
docs/                   report and presentation outline
params.yaml             paths, split and tuning settings
.github/workflows/ci.yml  runs the tests on every push
```

## Setup

Requires Python 3.12.

```bash
git clone https://github.com/Gish2003/sri-lankan-electricity-consumption-prediction.git
cd sri-lankan-electricity-consumption-prediction
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1      Git Bash: source .venv/Scripts/activate
# macOS / Linux:        source .venv/bin/activate
pip install -r requirements.txt          # runtime only (enough to run the app and the tests)
```

## Run the app locally
```bash
streamlit run app.py        # opens http://localhost:8501
```

## Run the tests
```bash
pip install pytest
python -m pytest -q
```

## Reproduce the whole pipeline (optional)

The trained model is already committed, so this is only needed to retrain.

```bash
pip install -r requirements-dev.txt                 # adds CatBoost, Optuna, MLflow, SHAP, plotting

# 1. Download RECON-SL from IEEE DataPort and unzip so that the CSVs are under data/data/
#    (the 5 GB smart-meter files are not needed; only monthly_consumption.csv and the Wave-1 tables).
python -m src.data_prep                             # -> data/processed/household_monthly.csv
python -m src.train --stage baselines               # linear regression, decision tree
python -m src.train --stage tune                    # LightGBM + CatBoost (Optuna), voting ensemble
python -m src.evaluate                              # comparison table, figures, model selection
python -m src.export_model                          # -> models/model.joblib, feature_schema.json
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse experiment runs
```
All settings (seed, split, trials) live in [params.yaml](params.yaml). The processed table is committed, so steps 2-5 also
work without downloading the raw data.

## Deployment (MLOps)
- **CI:** GitHub Actions installs `requirements.txt` and runs `pytest` on every push and pull request.
- **CD:** the app is deployed on Streamlit Community Cloud from the `main` branch; each push redeploys it automatically.
- **Tracking:** every training run is logged to MLflow (parameters, CV and test metrics, artifacts).
- **Reproducibility:** pinned dependencies, fixed seeds and a household-grouped split.

## Limitations
The model learns from a one-off household survey, so it under-predicts very heavy users (e.g. several ACs), and it only covers
LECO areas (Western/Southern Province). Treat outputs as estimates. Details are in the [report](docs/report.md).

## Credits
Data: Algama et al., *RECON-SL* (LIRNEasia / LECO), IEEE DataPort, 2025, CC BY 4.0. Built with pandas, scikit-learn, LightGBM,
CatBoost, Optuna, MLflow, SHAP, Streamlit and Plotly.
