# Mobile Money Financial Stress Prediction

## Objective
Predict whether a customer will experience liquidity stress in the next 30 days (`liquidity_stress_next_30d`) using 6 months (`M1`–`M6`, where `M1` is most recent and `M6` is oldest) of mobile money transaction and balance history.

## Evaluation
Weighted multi-metric score combining:
- **Log Loss (60% weight):** Measures probability accuracy and penalizes confident wrong predictions.
- **ROC-AUC (40% weight):** Measures ranking separation between stressed and non-stressed customers.

## Repository Structure
- `src/validation.py` — Weighted metric evaluation (`60% Log Loss + 40% ROC-AUC`) and snapshot-aware cross-validation splits
- `src/features.py` — 6-month cash-flow, balance trajectory, spending share, and recent-vs-baseline trend features
- `src/train.py` — Baseline Logistic Regression, HistGradientBoosting, probability calibration, and `Test.csv` prediction helper
- `src/interpret.py` — Permutation feature importance and highest Log Loss error inspection
- `notebooks/01_financial_stress_ml.ipynb` — End-to-end EDA, visualizations, model comparison, diagnostics, and recommendations
- `reports/figures/` — Saved charts and visual deliverables
