import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.validation import evaluate_predictions, get_splitter


def run_experiments(df, target_col="target", group_col="customer_id", n_splits=5):
    ignore_cols = {group_col, "cutoff_date", target_col}
    feature_cols = [
        c for c in df.columns
        if c not in ignore_cols and pd.api.types.is_numeric_dtype(df[c])
    ]
    X = df[feature_cols]
    y = df[target_col].astype(int).values

    splitter, groups = get_splitter(df, group_col=group_col, n_splits=n_splits)

    base_models = {
        "logreg": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000)),
        ]),
        "hist_gbdt": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=300,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                random_state=42,
            )),
        ]),
    }

    rows = []
    oof_store = {}

    for name, est in base_models.items():
        oof = np.zeros(len(df), dtype=float)
        for tr_idx, va_idx in (splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)):
            model = clone(est)
            model.fit(X.iloc[tr_idx], y[tr_idx])
            oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]

        oof_store[name] = oof
        rows.append({"model": name, **evaluate_predictions(y, oof)})

        for cal_method in ("sigmoid", "isotonic"):
            cal_oof = np.zeros(len(df), dtype=float)
            for tr_idx, va_idx in (splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)):
                cal_model = CalibratedClassifierCV(estimator=clone(est), method=cal_method, cv=3)
                cal_model.fit(X.iloc[tr_idx], y[tr_idx])
                cal_oof[va_idx] = cal_model.predict_proba(X.iloc[va_idx])[:, 1]

            cal_name = f"{name}_{cal_method}"
            oof_store[cal_name] = cal_oof
            rows.append({"model": cal_name, **evaluate_predictions(y, cal_oof)})

    results_df = pd.DataFrame(rows).sort_values("combined_loss").reset_index(drop=True)
    return results_df, oof_store, feature_cols
