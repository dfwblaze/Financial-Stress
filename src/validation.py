import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold


def evaluate_predictions(y_true, y_prob, eps=1e-15):
    """
    Evaluate predicted probabilities using:
    - Log Loss (60% weight, minimized)
    - ROC-AUC (40% weight, maximized -> 1 - roc_auc for combined loss)
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), eps, 1.0 - eps)

    ll = float(log_loss(y_true, y_prob, labels=[0, 1]))
    auc = float(roc_auc_score(y_true, y_prob))
    combined_loss = 0.60 * ll + 0.40 * (1.0 - auc)

    return {
        "log_loss": ll,
        "roc_auc": auc,
        "combined_loss": combined_loss,
    }


def make_snapshot_groups(df):
    """
    Build a composite profile key so multiple snapshots belonging to the same
    underlying customer stay in the same CV fold.
    """
    profile_cols = [
        c for c in ["arpu", "age", "gender", "region", "smartphone", "segment", "earning_pattern", "x_90_d_activity_rate"]
        if c in df.columns
    ]
    if not profile_cols:
        return None
    return df[profile_cols].astype(str).agg("|".join, axis=1)


def get_splitter(df, n_splits=5):
    """Use GroupKFold on customer profile snapshots if duplicate profiles exist, else StratifiedKFold."""
    groups = make_snapshot_groups(df)
    if groups is not None and groups.nunique() < len(df):
        splits = min(n_splits, groups.nunique())
        return GroupKFold(n_splits=splits), groups
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42), None
