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


def align_train_test_features(train_df, test_df, target_col="liquidity_stress_next_30d"):
    ignore_cols = {"ID", target_col}
    train_cols = [
        c for c in train_df.columns
        if c not in ignore_cols and pd.api.types.is_numeric_dtype(train_df[c])
    ]
    X_train = train_df[train_cols].copy()
    X_test = test_df.reindex(columns=train_cols, fill_value=0.0).copy()
    return X_train, X_test, train_cols


def get_candidate_models():
    return {
        "logreg": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000)),
        ]),
        "hist_gbdt": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=300,
                max_leaf_nodes=31,
                min_samples_leaf=25,
                l2_regularization=1.0,
                random_state=42,
            )),
        ]),
    }


def run_experiments(train_df, test_df=None, target_col="liquidity_stress_next_30d", n_splits=5):
    if test_df is not None:
        X, X_test, feature_cols = align_train_test_features(train_df, test_df, target_col=target_col)
    else:
        ignore_cols = {"ID", target_col}
        feature_cols = [
            c for c in train_df.columns
            if c not in ignore_cols and pd.api.types.is_numeric_dtype(train_df[c])
        ]
        X = train_df[feature_cols].copy()
        X_test = None

    y = train_df[target_col].astype(int).values
    splitter, groups = get_splitter(train_df, n_splits=n_splits)
    base_models = get_candidate_models()

    rows = []
    oof_store = {}
    test_store = {}

    for name, est in base_models.items():
        oof = np.zeros(len(train_df), dtype=float)
        test_preds = np.zeros(len(X_test), dtype=float) if X_test is not None else None
        splits = list(splitter.split(X, y, groups) if groups is not None else splitter.split(X, y))

        for tr_idx, va_idx in splits:
            model = clone(est)
            model.fit(X.iloc[tr_idx], y[tr_idx])
            oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
            if X_test is not None:
                test_preds += model.predict_proba(X_test)[:, 1] / len(splits)

        oof_store[name] = oof
        if X_test is not None:
            test_store[name] = test_preds
        rows.append({"model": name, **evaluate_predictions(y, oof)})

        for cal_method in ("sigmoid", "isotonic"):
            cal_oof = np.zeros(len(train_df), dtype=float)
            cal_test = np.zeros(len(X_test), dtype=float) if X_test is not None else None

            for tr_idx, va_idx in splits:
                cal_model = CalibratedClassifierCV(estimator=clone(est), method=cal_method, cv=3)
                cal_model.fit(X.iloc[tr_idx], y[tr_idx])
                cal_oof[va_idx] = cal_model.predict_proba(X.iloc[va_idx])[:, 1]
                if X_test is not None:
                    cal_test += cal_model.predict_proba(X_test)[:, 1] / len(splits)

            cal_name = f"{name}_{cal_method}"
            oof_store[cal_name] = cal_oof
            if X_test is not None:
                test_store[cal_name] = cal_test
            rows.append({"model": cal_name, **evaluate_predictions(y, cal_oof)})

    results_df = pd.DataFrame(rows).sort_values("combined_loss").reset_index(drop=True)
    return results_df, oof_store, test_store, feature_cols
