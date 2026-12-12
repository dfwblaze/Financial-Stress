import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def compute_permutation_importance(estimator, X_val, y_val, feature_cols, n_repeats=10, random_state=42):
    """Rank features by impact on negative log loss (higher importance = bigger loss drop when shuffled)."""
    res = permutation_importance(
        estimator,
        X_val,
        y_val,
        scoring="neg_log_loss",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    return (
        pd.DataFrame({
            "feature": feature_cols,
            "importance_mean": res.importances_mean,
            "importance_std": res.importances_std,
        })
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def get_top_log_loss_errors(df, y_true, y_prob, top_n=15, eps=1e-15):
    """Return rows with highest individual log loss so you can inspect confident mistakes."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), eps, 1.0 - eps)

    row_loss = -(y_true * np.log(y_prob) + (1 - y_true) * np.log(1.0 - y_prob))
    out = df.copy()
    out["y_true"] = y_true
    out["y_prob"] = y_prob
    out["row_log_loss"] = row_loss
    return out.sort_values("row_log_loss", ascending=False).head(top_n).reset_index(drop=True)
