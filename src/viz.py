"""
Visualization helpers for Slooze analytics using matplotlib and plotly.
"""
from __future__ import annotations

import logging
from typing import Optional

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import plotly.express as px
    _PLOTLY = True
except Exception:
    _PLOTLY = False

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# -----------------------------------------------------------------------------
# Matplotlib/Seaborn static plots
# -----------------------------------------------------------------------------

def plot_time_series(sales_daily: pd.DataFrame, category: Optional[str] = None):
    df = sales_daily.copy()
    if category:
        df = df[df["category"] == category]
    ts = df.groupby("period")["quantity"].sum().reset_index()
    plt.figure(figsize=(12, 4))
    sns.lineplot(data=ts, x="period", y="quantity")
    plt.title(f"Daily Demand{' - ' + category if category else ''}")
    plt.xlabel("Date")
    plt.ylabel("Units")
    plt.tight_layout()
    return plt.gca()


def plot_pareto(sales: pd.DataFrame):
    df = sales.groupby("sku")["net_sales"].sum().sort_values(ascending=False).reset_index()
    df["cum_share"] = df["net_sales"].cumsum() / df["net_sales"].sum()
    plt.figure(figsize=(12, 4))
    ax = sns.barplot(data=df.head(50), x="sku", y="net_sales", color="steelblue")
    ax.set_xticks([])
    ax2 = ax.twinx()
    ax2.plot(range(len(df.head(50))), df.head(50)["cum_share"], color="orange")
    ax.set_title("Pareto Chart - Top SKUs (Revenue)")
    ax.set_xlabel("SKUs")
    ax.set_ylabel("Revenue")
    ax2.set_ylabel("Cumulative Share")
    plt.tight_layout()
    return ax


def plot_heatmap(sales_daily: pd.DataFrame):
    pivot = sales_daily.pivot_table(index="store_id", columns="sku", values="quantity", aggfunc="sum", fill_value=0)
    plt.figure(figsize=(14, 6))
    sns.heatmap(pivot, cmap="YlGnBu")
    plt.title("Store vs SKU Demand Heatmap")
    plt.tight_layout()
    return plt.gca()


def plot_abc_curve(abc_df: pd.DataFrame):
    df = abc_df.sort_values("annual_value", ascending=False).reset_index(drop=True)
    df["cum_value"] = df["annual_value"].cumsum()
    df["cum_share"] = df["cum_value"] / df["annual_value"].sum()
    plt.figure(figsize=(10, 4))
    plt.plot(df.index + 1, df["cum_share"], marker="o")
    plt.axhline(0.8, color="red", linestyle="--", label="A cutoff")
    plt.axhline(0.95, color="orange", linestyle="--", label="B cutoff")
    plt.title("ABC Cumulative Value Curve")
    plt.xlabel("SKU Rank")
    plt.ylabel("Cumulative Share")
    plt.legend()
    plt.tight_layout()
    return plt.gca()


def plot_reorder_metrics(eoq_df: pd.DataFrame):
    df = eoq_df.sort_values("ROP", ascending=False).head(30)
    plt.figure(figsize=(12, 5))
    sns.barplot(data=df, x="sku", y="ROP", color="darkslateblue")
    plt.xticks([])
    plt.title("Top SKUs by Reorder Point")
    plt.ylabel("ROP (Units)")
    plt.tight_layout()
    return plt.gca()


def plot_supplier_ranking(scorecard: pd.DataFrame):
    df = scorecard.copy()
    df["score"] = (1 / (df["avg_lead_time"].clip(lower=1))) * df["on_time_pct"].fillna(0)
    df = df.sort_values("score", ascending=False)
    plt.figure(figsize=(10, 4))
    sns.barplot(data=df, x="supplier_id", y="score", color="teal")
    plt.title("Supplier Performance Score")
    plt.xticks(rotation=45)
    plt.tight_layout()
    return plt.gca()


# -----------------------------------------------------------------------------
# Plotly interactive (optional)
# -----------------------------------------------------------------------------

def plotly_time_series(sales_daily: pd.DataFrame, category: Optional[str] = None):
    if not _PLOTLY:
        return None
    df = sales_daily.copy()
    if category:
        df = df[df["category"] == category]
    ts = df.groupby("period")["quantity"].sum().reset_index()
    fig = px.line(ts, x="period", y="quantity", title=f"Daily Demand{' - ' + category if category else ''}")
    return fig


def plotly_forecast(fc: pd.DataFrame):
    if not _PLOTLY:
        return None
    fig = px.line(fc, x="ds", y="yhat", title="Forecast")
    if "yhat_lower" in fc.columns and "yhat_upper" in fc.columns:
        fig.add_scatter(x=fc["ds"], y=fc["yhat_lower"], mode="lines", name="Lower")
        fig.add_scatter(x=fc["ds"], y=fc["yhat_upper"], mode="lines", name="Upper")
    return fig
