# 5-minute presentation outline (7 slides, about 40 s each + demo)

Speaker target: about 650 spoken words in total. Export the slides as PDF for submission.

## Slide 1 - Title and problem (30 s)
**Predicting Household Electricity Use in Sri Lanka** · name, index, CM3720.
- Tariffs rose sharply in 2022-23; households and utilities want quick monthly kWh estimates.
- Goal: predict monthly kWh from simple facts about a home, and deploy it as a public app.

## Slide 2 - Dataset (40 s)
- RECON-SL (LIRNEasia + LECO, CC BY 4.0): about 4,000 households, monthly bills Oct 2022 - Oct 2024, Wave-1 survey.
- Used billing file + survey; skipped the 5 GB smart-meter data (only a subset of homes, out of scope).
- Processed table: 98,653 household-months, 38 features, published on Kaggle with a data card.
- Visual: `eda_target_distribution.png` (skewed, so log target) or `eda_appliance_effect.png` (median 90 kWh with no AC vs 326 with three).

## Slide 3 - Method (50 s)
- Split **by household** (no leakage): 3,238 train / 810 test households.
- Baselines: linear regression, decision tree. Complex: LightGBM, CatBoost, voting ensemble.
- Optuna tuning (40 / 15 trials) on 5-fold grouped CV; MLflow logs every run.
- Selection rule fixed in advance: lowest CV MAE.
- Visual: simple pipeline diagram (data -> features -> models -> MLflow -> app).

## Slide 4 - Results (50 s)
- Visual: `model_comparison.png` or the table (test MAE: median 66, linear 49.2, tree 56.7, CatBoost 49.2, ensemble 48.6, **LightGBM 48.4**).
- Honest message: best MAE and best CV, but only slightly better than linear regression; linear has better test R² on this one split.
- Typical error about 48 kWh on a median of 98 kWh.

## Slide 5 - What drives predictions (30 s)
- Visual: `shap_importance.png`.
- Fans, household size, refrigerators, total appliances, AC hours and count, area, expenditure.
- Limitation: under-predicts very heavy users (> 400 kWh).

## Slide 6 - Live demo (60-75 s)
Open https://lanka-electricity-predictor.streamlit.app/ (wake it up beforehand).
1. Default household -> about 97 kWh (median 98).
2. Set 2 ACs and 60 AC hours/week -> prediction rises; "AC hours" appears in the drivers chart.
3. Change the month -> the chart highlights it, small change.
4. Mention the warning for inconsistent inputs.
Fallback if the network fails: screenshots of the same three steps (take them in advance).

## Slide 7 - MLOps, limits and next steps (40 s)
- GitHub repo with regular commits, 35 tests, GitHub Actions CI, auto-deploy on Streamlit Cloud, MLflow tracking, pinned requirements.
- Limits: static survey, LECO areas only, heavy users, single split.
- Next: Wave 2/3 + smart-meter data, uncertainty intervals, tariff-based bill estimates.
- Links: app, GitHub, Kaggle dataset. Thank you / questions.

## Checklist before recording or presenting
- [ ] App opens in an incognito window; wake it up 5 minutes before.
- [ ] Screenshots of the demo saved as a fallback.
- [ ] Slides exported to PDF; time a full run-through (<= 5:00).
