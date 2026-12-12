import numpy as np
import pandas as pd


def _sum_months(df, prefix, suffix, months=(1, 2, 3, 4, 5, 6)):
    cols = [f"m{m}_{prefix}_{suffix}" for m in months if f"m{m}_{prefix}_{suffix}" in df.columns]
    if not cols:
        return pd.Series(0.0, index=df.index)
    return df[cols].sum(axis=1)


def _mean_months(df, prefix, suffix, months=(1, 2, 3, 4, 5, 6)):
    cols = [f"m{m}_{prefix}_{suffix}" for m in months if f"m{m}_{prefix}_{suffix}" in df.columns]
    if not cols:
        return pd.Series(np.nan, index=df.index)
    return df[cols].mean(axis=1)


def build_features(df, target_col="target"):
    """
    Engineer 6-month (m1..m6) cash-flow, balance trend, engagement shift,
    and categorical features for customer-level financial stress prediction.
    """
    out = df.copy()
    eps = 1e-6

    inflow_prefixes = ["received", "deposit", "transfer_from_bank"]
    outflow_prefixes = ["paybill", "merchantpay", "mm_send", "withdraw"]

    # Monthly total inflows, outflows, net flow, and balance
    for m in range(1, 7):
        in_val = sum(out.get(f"m{m}_{p}_total_value", 0.0) for p in inflow_prefixes)
        out_val = sum(out.get(f"m{m}_{p}_total_value", 0.0) for p in outflow_prefixes)
        in_vol = sum(out.get(f"m{m}_{p}_volume", 0.0) for p in inflow_prefixes)
        out_vol = sum(out.get(f"m{m}_{p}_volume", 0.0) for p in outflow_prefixes)

        out[f"m{m}_total_inflow_val"] = in_val
        out[f"m{m}_total_outflow_val"] = out_val
        out[f"m{m}_net_flow_val"] = in_val - out_val
        out[f"m{m}_in_out_val_ratio"] = (in_val + eps) / (out_val + eps)
        out[f"m{m}_total_inflow_vol"] = in_vol
        out[f"m{m}_total_outflow_vol"] = out_vol

    # Recent window (m1..m2) vs. prior baseline (m3..m6)
    recent_in = sum(out[f"m{m}_total_inflow_val"] for m in (1, 2)) / 2.0
    prior_in = sum(out[f"m{m}_total_inflow_val"] for m in (3, 4, 5, 6)) / 4.0

    recent_out = sum(out[f"m{m}_total_outflow_val"] for m in (1, 2)) / 2.0
    prior_out = sum(out[f"m{m}_total_outflow_val"] for m in (3, 4, 5, 6)) / 4.0

    recent_vol = sum(out[f"m{m}_total_inflow_vol"] + out[f"m{m}_total_outflow_vol"] for m in (1, 2)) / 2.0
    prior_vol = sum(out[f"m{m}_total_inflow_vol"] + out[f"m{m}_total_outflow_vol"] for m in (3, 4, 5, 6)) / 4.0

    out["inflow_trend_recent_vs_prior"] = (recent_in + eps) / (prior_in + eps)
    out["outflow_trend_recent_vs_prior"] = (recent_out + eps) / (prior_out + eps)
    out["volume_trend_recent_vs_prior"] = (recent_vol + eps) / (prior_vol + eps)
    out["net_flow_6m_total"] = sum(out[f"m{m}_net_flow_val"] for m in range(1, 7))
    out["in_out_6m_ratio"] = (sum(out[f"m{m}_total_inflow_val"] for m in range(1, 7)) + eps) / (
        sum(out[f"m{m}_total_outflow_val"] for m in range(1, 7)) + eps
    )

    # Balance trajectory & volatility across m1..m6
    bal_cols = [f"m{m}_daily_avg_bal" for m in range(1, 7) if f"m{m}_daily_avg_bal" in out.columns]
    if bal_cols:
        bal_mat = out[bal_cols]
        out["bal_6m_mean"] = bal_mat.mean(axis=1)
        out["bal_6m_std"] = bal_mat.std(axis=1)
        out["bal_6m_cv"] = out["bal_6m_std"] / (out["bal_6m_mean"].abs() + eps)
        if "m1_daily_avg_bal" in out.columns and "m6_daily_avg_bal" in out.columns:
            out["bal_m1_minus_m6"] = out["m1_daily_avg_bal"] - out["m6_daily_avg_bal"]
            out["bal_m1_to_m6_ratio"] = (out["m1_daily_avg_bal"] + eps) / (out["m6_daily_avg_bal"].abs() + eps)

    # Essential vs discretionary / cash-out share
    total_out_6m = sum(out[f"m{m}_total_outflow_val"] for m in range(1, 7)) + eps
    paybill_6m = sum(out.get(f"m{m}_paybill_total_value", 0.0) for m in range(1, 7))
    withdraw_6m = sum(out.get(f"m{m}_withdraw_total_value", 0.0) for m in range(1, 7))
    out["paybill_share_6m"] = paybill_6m / total_out_6m
    out["withdraw_share_6m"] = withdraw_6m / total_out_6m
    out["arpu_to_bal_ratio"] = out.get("arpu", 0.0) / (out.get("bal_6m_mean", 0.0).abs() + eps)

    # Encode categorical columns cleanly
    cat_cols = [c for c in ["gender", "region", "smartphone", "segment", "earning_pattern"] if c in out.columns]
    if cat_cols:
        out = pd.get_dummies(out, columns=cat_cols, drop_first=False, dtype=float)

    return out
