"""
Inventory and supplier metrics: ABC classification, EOQ, ROP, safety stock, and supplier KPIs.
"""
from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# -----------------------------------------------------------------------------
# ABC Analysis
# -----------------------------------------------------------------------------

def abc_classification(
    sales: pd.DataFrame,
    value_col: str = "net_sales",
    key_cols: Optional[list[str]] = None,
    thresholds: tuple[float, float] = (0.8, 0.95),
) -> pd.DataFrame:
    """Classify SKUs into A/B/C by cumulative share of value.

    thresholds: (A_cutoff, B_cutoff) as cumulative shares (e.g., 0.8, 0.95)
    key_cols: grouping dimensions for classification (e.g., ["sku"]).
    """
    if sales.empty:
        return sales
    if key_cols is None:
        key_cols = ["sku"]

    value = sales.groupby(key_cols)[value_col].sum().sort_values(ascending=False)
    df = value.reset_index(name="annual_value")
    total = df["annual_value"].sum()
    if total <= 0:
        df["share"] = 0.0
        df["cum_share"] = 0.0
        df["abc_class"] = "C"
        return df

    df["share"] = df["annual_value"] / total
    df = df.sort_values("annual_value", ascending=False).reset_index(drop=True)
    df["cum_share"] = df["share"].cumsum()

    a_cut, b_cut = thresholds
    df["abc_class"] = np.where(
        df["cum_share"] <= a_cut, "A",
        np.where(df["cum_share"] <= b_cut, "B", "C")
    )
    return df


# -----------------------------------------------------------------------------
# EOQ and ROP
# -----------------------------------------------------------------------------

def compute_eoq(
    annual_demand: float,
    ordering_cost: float,
    holding_cost_per_unit: float,
) -> float:
    """Economic Order Quantity EOQ = sqrt(2 * D * S / H)
    D = annual demand, S = ordering cost per order, H = holding cost per unit per year
    """
    if annual_demand <= 0 or ordering_cost <= 0 or holding_cost_per_unit <= 0:
        return 0.0
    return float(np.sqrt(2.0 * annual_demand * ordering_cost / holding_cost_per_unit))


def compute_safety_stock(
    daily_demand_std: float,
    lead_time_days: float,
    service_level_z: float = 1.65,
) -> float:
    """Safety stock = z * sigma_LT where sigma_LT = daily_demand_std * sqrt(lead_time_days).
    """
    if daily_demand_std <= 0 or lead_time_days <= 0:
        return 0.0
    sigma_lt = daily_demand_std * np.sqrt(lead_time_days)
    return float(service_level_z * sigma_lt)


def compute_rop(
    avg_daily_demand: float,
    lead_time_days: float,
    safety_stock: float,
) -> float:
    """ROP = (Average Daily Demand * Lead Time) + Safety Stock"""
    if avg_daily_demand < 0 or lead_time_days < 0 or safety_stock < 0:
        return 0.0
    return float(avg_daily_demand * lead_time_days + safety_stock)


def eoq_rop_per_sku(
    daily_sales: pd.DataFrame,
    sku_costs: pd.DataFrame,
    ordering_cost: float = 50.0,
    holding_rate: float = 0.25,
    lead_times: Optional[pd.DataFrame] = None,
    service_level_z: float = 1.65,
) -> pd.DataFrame:
    """Compute EOQ and ROP per SKU.

    daily_sales: columns [period, sku, quantity, net_sales]
    sku_costs: columns [sku, unit_cost]
    lead_times: optional columns [sku, lead_time_days] (avg)
    holding_rate: annual holding rate applied to unit cost to get H
    ordering_cost: per-PO cost S
    """
    if daily_sales.empty:
        return pd.DataFrame(columns=["sku", "annual_demand", "unit_cost", "EOQ", "ROP", "safety_stock"])

    # Demand stats
    demand_stats = (
        daily_sales.groupby("sku")["quantity"]
        .agg(avg_daily_demand="mean", std_daily_demand="std", annual_demand=lambda s: s.sum())
        .reset_index()
    )

    # Merge unit cost
    costs = sku_costs.groupby("sku")["unit_cost"].median().reset_index()
    df = demand_stats.merge(costs, on="sku", how="left")

    # Holding cost per unit H
    df["holding_cost_per_unit"] = df["unit_cost"].fillna(df["unit_cost"].median()).fillna(1.0) * holding_rate

    # Lead time per SKU
    if lead_times is not None and not lead_times.empty:
        lt = lead_times.groupby("sku")["lead_time_days"].mean().reset_index()
        df = df.merge(lt, on="sku", how="left")
    else:
        df["lead_time_days"] = 7.0

    # EOQ and safety stock, ROP
    df["EOQ"] = df.apply(
        lambda r: compute_eoq(r["annual_demand"], ordering_cost, r["holding_cost_per_unit"]),
        axis=1,
    )
    df["safety_stock"] = df.apply(
        lambda r: compute_safety_stock(max(r["std_daily_demand"], 0.01), max(r["lead_time_days"], 0.01), service_level_z),
        axis=1,
    )
    df["ROP"] = df.apply(
        lambda r: compute_rop(max(r["avg_daily_demand"], 0.0), max(r["lead_time_days"], 0.0), r["safety_stock"]),
        axis=1,
    )

    return df[["sku", "annual_demand", "unit_cost", "EOQ", "ROP", "safety_stock", "avg_daily_demand", "std_daily_demand", "lead_time_days"]]


# -----------------------------------------------------------------------------
# Supplier metrics
# -----------------------------------------------------------------------------

def supplier_lead_time_metrics(purchases: pd.DataFrame) -> pd.DataFrame:
    """Compute avg and variance of lead time per supplier and fill rate proxy.
    Expects purchases with columns: supplier_id, lead_time_days, quantity
    """
    if purchases.empty:
        return pd.DataFrame(columns=["supplier_id", "avg_lead_time", "std_lead_time", "orders", "avg_qty"])

    df = purchases.copy()
    if "lead_time_days" not in df.columns:
        if "po_date" in df.columns and "receipt_date" in df.columns:
            df["lead_time_days"] = (pd.to_datetime(df["receipt_date"]) - pd.to_datetime(df["po_date"])) .dt.days
        else:
            df["lead_time_days"] = np.nan

    metrics = (
        df.groupby("supplier_id")
        .agg(
            avg_lead_time=("lead_time_days", "mean"),
            std_lead_time=("lead_time_days", "std"),
            orders=("supplier_id", "count"),
            avg_qty=("quantity", "mean"),
        )
        .reset_index()
    )
    return metrics


def supplier_reliability(
    purchases: pd.DataFrame,
    on_time_window: int = 0,
) -> pd.DataFrame:
    """Compute on-time percentage per supplier.
    If on_time_window=0, treats receipt_date <= expected (po_date + lead_time) as on-time when expected present.
    If expected is not present, uses a heuristic: deliveries within median lead time per supplier.
    """
    if purchases.empty:
        return pd.DataFrame(columns=["supplier_id", "on_time_pct"])

    df = purchases.copy()
    df["po_date"] = pd.to_datetime(df["po_date"], errors="coerce")
    df["receipt_date"] = pd.to_datetime(df["receipt_date"], errors="coerce")
    if "expected_date" in df.columns:
        df["expected_date"] = pd.to_datetime(df["expected_date"], errors="coerce")
        df["on_time"] = (df["receipt_date"] - df["expected_date"]).dt.days <= on_time_window
    else:
        # Use supplier median lead time as expected
        df["lead_time_days"] = (df["receipt_date"] - df["po_date"]).dt.days
        med_lt = df.groupby("supplier_id")["lead_time_days"].transform("median")
        df["expected_date"] = df["po_date"] + pd.to_timedelta(med_lt, unit="D")
        df["on_time"] = (df["receipt_date"] - df["expected_date"]).dt.days <= on_time_window

    rel = df.groupby("supplier_id")["on_time"].mean().reset_index(name="on_time_pct")
    return rel


def supplier_scorecard(purchases: pd.DataFrame) -> pd.DataFrame:
    """Combine lead time stats and reliability into a single scorecard."""
    lt = supplier_lead_time_metrics(purchases)
    rel = supplier_reliability(purchases)
    if lt.empty and rel.empty:
        return pd.DataFrame(columns=["supplier_id", "avg_lead_time", "std_lead_time", "orders", "avg_qty", "on_time_pct"]) 
    return lt.merge(rel, on="supplier_id", how="outer")
