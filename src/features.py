import numpy as np
import pandas as pd


def _find_col(df, candidates):
    lower_map = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return None


def _direction_masks(series, amounts):
    if series is None:
        return amounts > 0, amounts < 0

    s = series.astype(str).str.lower().str.strip()
    is_in = s.str.contains(r"\b(in|inflow|credit|cr|deposit|receive|received|cash_in)\b", regex=True)
    is_out = s.str.contains(r"\b(out|outflow|debit|dr|withdraw|withdrawal|send|sent|pay|payment|cash_out)\b", regex=True)

    unset = (~is_in) & (~is_out)
    if unset.any():
        is_in = is_in | (unset & (amounts > 0))
        is_out = is_out | (unset & (amounts < 0))
    return is_in, is_out


def build_features(tx_df, labels_df=None, cutoff_col="cutoff_date", lookback_days=180):
    """
    Aggregate up to 180 days (6 months) of mobile money transactions strictly up to
    each customer's cutoff date to capture early signs of financial stress.
    """
    cust_col = _find_col(tx_df, ["customer_id", "user_id", "account_id", "msisdn"])
    time_col = _find_col(tx_df, ["timestamp", "tx_date", "transaction_date", "date", "created_at"])
    amt_col = _find_col(tx_df, ["amount", "tx_amount", "transaction_amount", "value"])
    type_col = _find_col(tx_df, ["tx_type", "transaction_type", "direction", "type", "entry_type"])
    bal_col = _find_col(tx_df, ["balance_after", "balance", "post_balance", "running_balance"])
    status_col = _find_col(tx_df, ["status", "tx_status", "state"])

    if not all([cust_col, time_col, amt_col]):
        raise ValueError(f"Missing required columns in transactions: {list(tx_df.columns)}")

    tx = tx_df.copy()
    tx[time_col] = pd.to_datetime(tx[time_col], errors="coerce")
    tx = tx.dropna(subset=[cust_col, time_col, amt_col]).copy()
    tx["signed_amt"] = tx[amt_col].astype(float)
    tx["abs_amt"] = tx["signed_amt"].abs()

    is_in, is_out = _direction_masks(tx[type_col] if type_col else None, tx["signed_amt"])
    tx["inflow"] = np.where(is_in, tx["abs_amt"], 0.0)
    tx["outflow"] = np.where(is_out, tx["abs_amt"], 0.0)
    tx["is_in"] = is_in.astype(int)
    tx["is_out"] = is_out.astype(int)

    if status_col:
        st = tx[status_col].astype(str).str.lower()
        tx["is_failed"] = st.str.contains(r"fail|declin|reject|error|cancel", regex=True).astype(int)
    else:
        tx["is_failed"] = 0

    if labels_df is not None and cutoff_col in labels_df.columns:
        cutoffs = labels_df[[cust_col, cutoff_col]].drop_duplicates().copy()
        cutoffs[cutoff_col] = pd.to_datetime(cutoffs[cutoff_col])
    else:
        cutoffs = (
            tx.groupby(cust_col, as_index=False)[time_col]
            .max()
            .rename(columns={time_col: cutoff_col})
        )

    df = tx.merge(cutoffs, on=cust_col, how="inner")
    df["days_before_cutoff"] = (df[cutoff_col] - df[time_col]).dt.total_seconds() / 86400.0
    df = df[(df["days_before_cutoff"] >= 0) & (df["days_before_cutoff"] <= lookback_days)].copy()

    grp_keys = [cust_col, cutoff_col]
    parts = [cutoffs.set_index(grp_keys)]

    for w in [7, 14, 30, 90, 180]:
        sub = df[df["days_before_cutoff"] <= w]
        agg = sub.groupby(grp_keys).agg(
            **{
                f"tx_cnt_{w}d": ("abs_amt", "count"),
                f"tx_sum_{w}d": ("abs_amt", "sum"),
                f"tx_mean_{w}d": ("abs_amt", "mean"),
                f"inflow_sum_{w}d": ("inflow", "sum"),
                f"inflow_cnt_{w}d": ("is_in", "sum"),
                f"outflow_sum_{w}d": ("outflow", "sum"),
                f"outflow_cnt_{w}d": ("is_out", "sum"),
                f"active_days_{w}d": (time_col, lambda s: s.dt.normalize().nunique()),
                f"failed_cnt_{w}d": ("is_failed", "sum"),
            }
        )
        if bal_col:
            bal_agg = sub.sort_values(time_col).groupby(grp_keys)[bal_col].agg(
                **{
                    f"bal_end_{w}d": "last",
                    f"bal_min_{w}d": "min",
                    f"bal_mean_{w}d": "mean",
                }
            )
            agg = agg.join(bal_agg)
        parts.append(agg)

    recency = df.groupby(grp_keys)["days_before_cutoff"].min().to_frame("days_since_last_tx")
    parts.append(recency)

    out = pd.concat(parts, axis=1).reset_index()

    count_sum_cols = [
        c for c in out.columns
        if c.startswith(("tx_cnt_", "tx_sum_", "inflow_sum_", "inflow_cnt_", "outflow_sum_", "outflow_cnt_", "active_days_", "failed_cnt_"))
    ]
    out[count_sum_cols] = out[count_sum_cols].fillna(0.0)

    eps = 1e-6
    monthly_in_180d = out["inflow_sum_180d"] / 6.0
    monthly_out_180d = out["outflow_sum_180d"] / 6.0
    monthly_cnt_180d = out["tx_cnt_180d"] / 6.0

    out["net_flow_30d"] = out["inflow_sum_30d"] - out["outflow_sum_30d"]
    out["in_out_ratio_30d"] = (out["inflow_sum_30d"] + eps) / (out["outflow_sum_30d"] + eps)
    out["inflow_vs_6m_avg_30d"] = (out["inflow_sum_30d"] + eps) / (monthly_in_180d + eps)
    out["outflow_vs_6m_avg_30d"] = (out["outflow_sum_30d"] + eps) / (monthly_out_180d + eps)
    out["freq_vs_6m_avg_30d"] = (out["tx_cnt_30d"] + eps) / (monthly_cnt_180d + eps)
    out["fail_rate_30d"] = out["failed_cnt_30d"] / (out["tx_cnt_30d"] + eps)

    if "bal_end_30d" in out.columns and "bal_mean_180d" in out.columns:
        out["bal_ratio_30d_vs_6m"] = out["bal_end_30d"] / (out["bal_mean_180d"].abs() + eps)

    if labels_df is not None and "target" in labels_df.columns:
        out = out.merge(labels_df[[cust_col, "target"]].drop_duplicates(), on=cust_col, how="left")

    return out
