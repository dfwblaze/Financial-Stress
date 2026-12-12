import numpy as np
import pandas as pd


def build_features(df):
    """
    Engineer 6-month (M1=most recent .. M6=oldest) cash-flow, balance trajectory,
    spending share, and behavioral shift features for mobile money liquidity stress.
    """
    out = df.copy()
    eps = 1e-6

    inflow_prefixes = ["received", "deposit", "transfer_from_bank"]
    outflow_prefixes = ["paybill", "merchantpay", "mm_send", "withdraw"]

    # Monthly inflows, outflows, net flow, and ratios (M1 = most recent, M6 = oldest)
    for m in range(1, 7):
        in_val = sum(out[f"m{m}_{p}_total_value"] for p in inflow_prefixes if f"m{m}_{p}_total_value" in out.columns)
        out_val = sum(out[f"m{m}_{p}_total_value"] for p in outflow_prefixes if f"m{m}_{p}_total_value" in out.columns)
        in_vol = sum(out[f"m{m}_{p}_volume"] for p in inflow_prefixes if f"m{m}_{p}_volume" in out.columns)
        out_vol = sum(out[f"m{m}_{p}_volume"] for p in outflow_prefixes if f"m{m}_{p}_volume" in out.columns)

        out[f"m{m}_total_inflow_val"] = in_val
        out[f"m{m}_total_outflow_val"] = out_val
        out[f"m{m}_net_flow_val"] = in_val - out_val
        out[f"m{m}_in_out_val_ratio"] = (in_val + eps) / (out_val + eps)
        out[f"m{m}_total_inflow_vol"] = in_vol
        out[f"m{m}_total_outflow_vol"] = out_vol

    # Recent window (M1..M2) vs. prior baseline (M3..M6)
    recent_in = sum(out[f"m{m}_total_inflow_val"] for m in (1, 2)) / 2.0
    prior_in = sum(out[f"m{m}_total_inflow_val"] for m in (3, 4, 5, 6)) / 4.0

    recent_out = sum(out[f"m{m}_total_outflow_val"] for m in (1, 2)) / 2.0
    prior_out = sum(out[f"m{m}_total_outflow_val"] for m in (3, 4, 5, 6)) / 4.0

    recent_vol = sum(out[f"m{m}_total_inflow_vol"] + out[f"m{m}_total_outflow_vol"] for m in (1, 2)) / 2.0
    prior_vol = sum(out[f"m{m}_total_inflow_vol"] + out[f"m{m}_total_outflow_vol"] for m in (3, 4, 5, 6)) / 4.0

    out["inflow_trend_recent_vs_prior"] = (recent_in + eps) / (prior_in + eps)
    out["outflow_trend_recent_vs_prior"] = (recent_out + eps) / (prior_out + eps)
    out["volume_trend_recent_vs_prior"] = (recent_vol + eps) / (prior_vol + eps)
    out["net_flow_recent_2m"] = sum(out[f"m{m}_net_flow_val"] for m in (1, 2))
    out["net_flow_6m_total"] = sum(out[f"m{m}_net_flow_val"] for m in range(1, 7))
    out["in_out_6m_ratio"] = (sum(out[f"m{m}_total_inflow_val"] for m in range(1, 7)) + eps) / (
        sum(out[f"m{m}_total_outflow_val"] for m in range(1, 7)) + eps
    )

    # Balance level, erosion (M1 vs M6 and M1 vs M2..M6), and volatility
    bal_cols = [f"m{m}_daily_avg_bal" for m in range(1, 7) if f"m{m}_daily_avg_bal" in out.columns]
    if bal_cols:
        bal_mat = out[bal_cols]
        out["bal_6m_mean"] = bal_mat.mean(axis=1)
        out["bal_6m_min"] = bal_mat.min(axis=1)
        out["bal_6m_max"] = bal_mat.max(axis=1)
        out["bal_6m_std"] = bal_mat.std(axis=1)
        out["bal_6m_cv"] = out["bal_6m_std"] / (out["bal_6m_mean"].abs() + eps)

        if "m1_daily_avg_bal" in out.columns and "m6_daily_avg_bal" in out.columns:
            out["bal_m1_minus_m6"] = out["m1_daily_avg_bal"] - out["m6_daily_avg_bal"]
            out["bal_m1_to_m6_ratio"] = (out["m1_daily_avg_bal"] + eps) / (out["m6_daily_avg_bal"].abs() + eps)
            out["bal_m1_to_6m_mean_ratio"] = (out["m1_daily_avg_bal"] + eps) / (out["bal_6m_mean"].abs() + eps)

        if "m1_daily_avg_bal" in out.columns and "m2_daily_avg_bal" in out.columns:
            out["bal_m1_minus_m2"] = out["m1_daily_avg_bal"] - out["m2_daily_avg_bal"]

    # Spending & cash-out composition across 6 months
    total_out_6m = sum(out[f"m{m}_total_outflow_val"] for m in range(1, 7)) + eps
    paybill_6m = sum(out[f"m{m}_paybill_total_value"] for m in range(1, 7) if f"m{m}_paybill_total_value" in out.columns)
    merchant_6m = sum(out[f"m{m}_merchantpay_total_value"] for m in range(1, 7) if f"m{m}_merchantpay_total_value" in out.columns)
    send_6m = sum(out[f"m{m}_mm_send_total_value"] for m in range(1, 7) if f"m{m}_mm_send_total_value" in out.columns)
    withdraw_6m = sum(out[f"m{m}_withdraw_total_value"] for m in range(1, 7) if f"m{m}_withdraw_total_value" in out.columns)

    out["paybill_share_6m"] = paybill_6m / total_out_6m
    out["merchant_share_6m"] = merchant_6m / total_out_6m
    out["mm_send_share_6m"] = send_6m / total_out_6m
    out["withdraw_share_6m"] = withdraw_6m / total_out_6m

    if "arpu" in out.columns and "bal_6m_mean" in out.columns:
        out["arpu_to_bal_ratio"] = out["arpu"] / (out["bal_6m_mean"].abs() + eps)

    # One-hot encode categorical profile columns
    cat_cols = [c for c in ["gender", "region", "smartphone", "segment", "earning_pattern"] if c in out.columns]
    if cat_cols:
        out = pd.get_dummies(out, columns=cat_cols, drop_first=False, dtype=float)

    return out
