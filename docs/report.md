# Predicting Monthly Household Electricity Consumption in Sri Lanka

**CM3720 Machine Learning - Continuous Assessment (individual)**
Student: _name / index number_  ·  Date: December 2026

**Links** - Live app: https://lanka-electricity-predictor.streamlit.app/ · Code: https://github.com/Gish2003/sri-lankan-electricity-consumption-prediction · Published dataset (Kaggle): https://www.kaggle.com/datasets/deepdivas/recon-sl-house-electricity-consumptionprocessed

---

## 1. Problem and motivation
Electricity tariffs in Sri Lanka rose sharply in 2022-23, and households and utilities both need a quick way to estimate how much power a
home is likely to use. This project builds a regression model that predicts a household's **monthly electricity consumption (kWh)** from
characteristics that are easy to collect (house size, family size, appliances, air conditioners, area, ...) plus the calendar month, and serves
it through a public web app. Possible uses are household budgeting, energy-saving advice and demand planning by a utility such as LECO.

## 2. Dataset
**RECON-SL** (Residential Electricity Consumption Dataset for Sri Lanka; LIRNEasia with Lanka Electricity Company; Algama et al., 2025;
IEEE DataPort, DOI 10.21227/n1dk-q860; CC BY 4.0). It covers about 4,000 LECO households in Western and Southern Province with
monthly billing data (Oct 2022 - Oct 2024), three survey waves and smart-meter data for a subset.

I used the **monthly billing file** (target) and the **Wave-1 household survey** (features). The 5 GB smart-meter data and Waves 2-3 were left out on purpose:
only about a third of households have smart meters, and static survey features are exactly what a user can type into a form.

The processed table (98,653 household-months × 42 columns, 4,048 households) is documented in the data card (`DATA_CARD.md`) and published on Kaggle (https://www.kaggle.com/datasets/deepdivas/recon-sl-house-electricity-consumptionprocessed).

## 3. Data preparation
- **Target cleaning:** some values contained thousands separators ("1,159"); they were converted to numbers. 590 missing and 2,332 zero readings
  (vacant homes or meter faults) were dropped, and values were capped at the 99.9th percentile (1,409 kWh). Final median: 98 kWh/month.
- **Features (38):** 11 categorical (service area, house type, socio-economic class, water heating, solar, ...) and 27 numeric (floor area, members, expenditure,
  counts of 14 appliance types, AC count and weekly AC hours, fans, bulbs, children, elderly, hours at home, month of year).
  Survey answers are static, so they repeat across a household's 25 months. `year` was excluded because trees cannot extrapolate beyond 2022-24.
- **Exploration** (`notebooks/01_eda.ipynb`): consumption is strongly right-skewed (so the model uses `log1p(kWh)`); seasonality is mild; the median is 90 kWh in homes
  without AC and 326 kWh in homes with three; expenditure correlates with use (Spearman 0.40).
- **Split:** 80/20 **by household** (3,238 train / 810 test households), so no household appears on both sides. Tuning used 5-fold GroupKFold on the training set.
  A random row split would leak a household's own history into the test set and give over-optimistic scores.

## 4. Models and tuning
| Role | Model | Notes |
|---|---|---|
| Baseline | Linear regression | imputation, scaling, one-hot encoding |
| Baseline | Decision tree | depth 8 |
| Complex | **LightGBM** | gradient-boosted trees, native categorical handling |
| Complex | **CatBoost** | gradient boosting with ordered target statistics |
| Complex | Voting ensemble | equal-weight average of LightGBM and CatBoost (log space) |

**Tuning:** Optuna (TPE sampler) minimising 5-fold grouped CV MAE in kWh: 40 trials for LightGBM (objective regression/Huber, trees, learning rate,
leaves, minimum leaf size, feature and row sampling, L2, categorical smoothing) and 15 trials for CatBoost (iterations, learning rate, depth, L2, randomness).
The best LightGBM uses the Huber objective, 400 trees, 8 leaves, learning rate 0.027, and a minimum of 95 rows per leaf: a small, heavily regularised model. A first, narrower search space barely
beat linear regression; widening it (Huber loss, smaller leaves) fixed that. All runs, parameters and metrics are logged in **MLflow**.

**Selection rule (fixed before looking at the test set):** the tuned model with the lowest CV MAE is deployed. This was LightGBM (50.2 kWh), narrowly ahead of the ensemble (50.4) and CatBoost (51.2).
LightGBM is also the lightest to deploy (0.1 MB model file) and gives exact per-feature contributions for the app.

## 5. Results
Held-out test set: 810 households, 19,750 household-months.

| Model | CV MAE | CV R² | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|
| Median predictor | - | - | 66.0 | 118.9 | -0.05 |
| Linear regression | 53.8 | -0.07 | 49.2 | **86.0** | **0.45** |
| Decision tree | 57.8 | 0.18 | 56.7 | 105.6 | 0.17 |
| CatBoost (tuned) | 51.2 | 0.31 | 49.2 | 92.5 | 0.36 |
| Voting ensemble | 50.4 | 0.32 | 48.6 | 92.1 | 0.37 |
| **LightGBM (tuned)** | **50.2** | **0.33** | **48.4** | 92.1 | 0.37 |

(All errors in kWh/month. Figures: `reports/figures/model_comparison.png`, `pred_vs_actual.png`, `error_by_band.png`, `shap_importance.png`.)

**Interpretation, stated honestly.**
- The tuned LightGBM has the best MAE both in cross-validation and on the test households, and is much better than the median guess (48 vs 66 kWh) and the decision tree.
- Its advantage over the linear baseline is **small**: 0.8 kWh in test MAE. On the single test split, linear regression actually has better RMSE and R². In cross-validation, however,
  linear regression is unstable (R² -0.07) and LightGBM is clearly better (R² 0.33), so the test split favouring it is partly luck of which heavy users fell into 810 households.
- Overall R² is low (0.3-0.45). Survey features describe a household's equipment but not how it is used. Errors are largest for rare households above 400 kWh (MAE about 320-355), which the model
  under-predicts (three ACs gives about 185 kWh against a dataset median of about 326).
- **Most influential features (SHAP):** number of fans, household members, refrigerators, total appliances, weekly AC hours, service area, number of ACs, washing machines and expenditure.
  These match intuition: bigger, better-equipped, AC-using households consume more.

## 6. Application and deployment
The **Streamlit** app (`app.py`) has a sidebar form for the household (grouped into home, appliances and energy), and shows the predicted kWh for a chosen month with the model's typical error, a comparison with the dataset median,
a 12-month profile (Plotly), the top features driving the prediction (SHAP) and an "About" panel with limitations and the data credit. Inputs are bounded to ranges seen in training, with warnings for inconsistent values
(e.g. more children + elderly than members); the inference module rejects invalid values.

**MLOps:** code on GitHub with regular commits; 35 pytest tests (data cleaning, group split without leakage, feature handling, inference sanity such as "more ACs gives a higher prediction", app smoke tests);
GitHub Actions runs the tests on every push; Streamlit Community Cloud redeploys from `main` automatically; MLflow tracks experiments; pinned requirements split into runtime and development sets.
The public app is at https://lanka-electricity-predictor.streamlit.app/.

## 7. Limitations and future work
- **Static features:** Wave-1 answers are applied to all 25 months, so changes in a household (new AC, moving) are invisible.
- **Heavy users:** under-prediction above about 400 kWh; outputs there should be read as lower bounds.
- **Self-reported data:** expenditure and appliance counts have recall bias (noted by the dataset authors).
- **Geography:** LECO areas only; not representative of all of Sri Lanka or of CEB customers.
- **Single split:** test metrics come from one 810-household split; repeated splits would give confidence intervals.
- **Tariff effects:** 2022-23 price changes are not modelled explicitly.
- **Future work:** use Wave 2/3 surveys and smart-meter profiles, add uncertainty (quantile regression) and a heavy-user model, use tariff slabs to convert kWh to a bill, and monitor drift in the deployed app.

## 8. Conclusion
A complete, reproducible pipeline - from RECON-SL billing and survey tables to a deployed, explained prediction app - was built. A tuned LightGBM predicts a household's monthly use to within about 48 kWh on average
for unseen households, modestly better than a linear baseline, and the report is explicit about where it does not work (very heavy users).

## References
1. Algama, C. et al. (2025). *Residential Electricity Consumption Dataset for Sri Lanka (RECON-SL)*. LIRNEasia / LECO, IEEE DataPort. https://doi.org/10.21227/n1dk-q860 (CC BY 4.0).
2. Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.
3. Prokhorenkova, L. et al. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS*.
4. Akiba, T. et al. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*.
5. Lundberg, S. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
6. Zaharia, M. et al. (2018). Accelerating the machine learning lifecycle with MLflow. *IEEE Data Eng. Bull.*
7. Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*.
8. Streamlit (https://streamlit.io) and Plotly (https://plotly.com) documentation.
