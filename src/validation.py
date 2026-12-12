import numpy as np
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


def get_splitter(df, group_col="customer_id", n_splits=5):
    """Group by customer_id when present so customer history never leaks across folds."""
    if group_col and group_col in df.columns:
        splits = min(n_splits, df[group_col].nunique())
        return GroupKFold(n_splits=splits), df[group_col]
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42), None
