"""
Forecasting utilities using Prophet (preferred) or SARIMAX fallback.

Functions:
- prepare_ts(df, sku, date_col, y_col): format (ds, y) for prophet
- prophet_forecast(ts, horizon_days): returns forecast dataframe
- prophet_forecast_with_regressors(ts, future_regressors, regressor_cols, horizon_days): with external regressors
- sarimax_forecast(ts, horizon_days): returns forecast dataframe
- forecast_top_skus(daily_sales, top_k, horizon_days, use_regressors): batch forecasting
- evaluate_forecast(actual, forecast): MAPE, RMSE, MAE
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

try:
    from prophet import Prophet  # type: ignore
    _PROPHET_AVAILABLE = True
except Exception:
    _PROPHET_AVAILABLE = False

try:
    import statsmodels.api as sm  # type: ignore
    _SM_AVAILABLE = True
except Exception:
    _SM_AVAILABLE = False


@dataclass
class ForecastResult:
    sku: str
    method: str
    forecast: pd.DataFrame
    metrics: Optional[Dict[str, float]] = None


# -----------------------------------------------------------------------------
# Preparation
# -----------------------------------------------------------------------------

def prepare_ts(
    df: pd.DataFrame,
    date_col: str = "period",
    y_col: str = "quantity",
) -> pd.DataFrame:
    out = df.copy()
    out = out[[date_col, y_col]].rename(columns={date_col: "ds", y_col: "y"})
    out = out.sort_values("ds")
    out = out.groupby("ds")["y"].sum().reset_index()
    return out


# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------

def prophet_forecast(ts: pd.DataFrame, horizon_days: int = 90) -> pd.DataFrame:
    if not _PROPHET_AVAILABLE:
        raise RuntimeError("Prophet is not available in this environment.")
    m = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False)
    m.fit(ts)
    future = m.make_future_dataframe(periods=horizon_days)
    fcst = m.predict(future)
    return fcst  # has ds, yhat, yhat_lower, yhat_upper


def prophet_forecast_with_regressors(
    ts: pd.DataFrame,
    future_regressors: pd.DataFrame,
    regressor_cols: List[str],
    horizon_days: int = 90,
) -> pd.DataFrame:
    """Prophet forecast with external regressors.

    ts: columns [ds, y]
    future_regressors: columns [ds] + regressor_cols covering history and future horizon
    """
    if not _PROPHET_AVAILABLE:
        raise RuntimeError("Prophet is not available in this environment.")
    m = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False)
    for c in regressor_cols:
        m.add_regressor(c)
    # Merge regressors into history
    hist = ts.merge(future_regressors, on="ds", how="left").sort_values("ds")
    for c in regressor_cols:
        med = float(hist[c].median()) if c in hist.columns else 0.0
        hist[c] = hist[c].ffill().bfill().fillna(med)
    m.fit(hist)
    future = m.make_future_dataframe(periods=horizon_days)
    future = future.merge(future_regressors, on="ds", how="left").sort_values("ds")
    for c in regressor_cols:
        med = float(hist[c].median())
        future[c] = future[c].ffill().bfill().fillna(med)
    fcst = m.predict(future)
    return fcst


def sarimax_forecast(ts: pd.DataFrame, horizon_days: int = 90) -> pd.DataFrame:
    if not _SM_AVAILABLE:
        raise RuntimeError("statsmodels is not available in this environment.")
    y = ts.set_index("ds")["y"].asfreq("D").fillna(0.0)
    # Lightweight SARIMA(1,1,1)x(1,1,1,7)
    model = sm.tsa.statespace.SARIMAX(y, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7), enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    forecast = res.get_forecast(steps=horizon_days)
    fc = forecast.summary_frame()[["mean", "mean_ci_lower", "mean_ci_upper"]].reset_index()
    fc.rename(columns={"index": "ds", "mean": "yhat", "mean_ci_lower": "yhat_lower", "mean_ci_upper": "yhat_upper"}, inplace=True)
    return fc


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------

def evaluate_forecast(actual: pd.Series, predicted: pd.Series) -> Dict[str, float]:
    actual = actual.astype(float)
    predicted = predicted.astype(float)
    mae = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mape = float(np.mean(np.where(actual != 0, np.abs((actual - predicted) / actual), 0))) * 100
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


# -----------------------------------------------------------------------------
# Orchestration
# -----------------------------------------------------------------------------

def forecast_single_series(
    series: pd.DataFrame,
    horizon_days: int = 90,
    use_prophet_first: bool = True,
) -> Tuple[str, pd.DataFrame]:
    """Try Prophet first, fallback to SARIMAX. Returns (method, forecast_df)."""
    if use_prophet_first and _PROPHET_AVAILABLE:
        try:
            fc = prophet_forecast(series, horizon_days)
            return ("prophet", fc)
        except Exception as e:
            logger.warning("Prophet failed, falling back to SARIMAX: %s", e)
    if _SM_AVAILABLE:
        fc = sarimax_forecast(series, horizon_days)
        return ("sarimax", fc)
    raise RuntimeError("No forecasting backend available")


def forecast_top_skus(
    daily_sales: pd.DataFrame,
    top_k: int = 10,
    horizon_days: int = 90,
    min_history_days: int = 90,
    use_regressors: bool = True,
) -> List[ForecastResult]:
    """Select top-K SKUs by recent revenue and forecast each.

    daily_sales expects columns: period, sku, quantity, net_sales
    """
    if daily_sales.empty:
        return []

    # Rank SKUs by last 90 days net_sales
    recent_cut = daily_sales["period"].max() - pd.Timedelta(days=90)
    ranking = (
        daily_sales[daily_sales["period"] > recent_cut]
        .groupby("sku")["net_sales"].sum()
        .sort_values(ascending=False)
        .head(top_k)
        .index.tolist()
    )

    results: List[ForecastResult] = []
    for sku in ranking:
        sku_df = daily_sales[daily_sales["sku"] == sku].copy()
        # Aggregate across stores/categories to one record per day per SKU
        sku_series = (
            sku_df.groupby("period", as_index=False)["quantity"].sum()
            .rename(columns={"period": "ds", "quantity": "y"})
            .sort_values("ds")
        )
        sku_series = sku_series.set_index("ds").asfreq("D").fillna(0.0).reset_index()
        if len(sku_series) < min_history_days:
            logger.info("Skipping %s (insufficient history)", sku)
            continue

        if use_regressors and _PROPHET_AVAILABLE:
            # Build daily regressors aggregated across stores
            reg_raw = sku_df[["period", "net_sales", "gross_sales", "quantity"]]
            reg = (
                reg_raw.groupby("period", as_index=False)[["net_sales", "gross_sales", "quantity"]].sum()
                .rename(columns={"period": "ds"})
                .sort_values("ds")
            )
            reg["quantity_safe"] = reg["quantity"].replace(0, np.nan)
            reg["price"] = (reg["net_sales"] / reg["quantity_safe"]).ffill().bfill()
            reg["price"] = reg["price"].fillna(reg["net_sales"].median())
            reg["discount_rate"] = (1.0 - (reg["net_sales"] / reg["gross_sales"].replace(0, np.nan))).clip(lower=0).fillna(0.0)
            reg = reg.set_index("ds").asfreq("D").ffill().bfill().reset_index()[["ds", "price", "discount_rate"]]
            try:
                fc = prophet_forecast_with_regressors(sku_series[["ds", "y"]], reg, ["price", "discount_rate"], horizon_days=horizon_days)
                method = "prophet+xreg"
            except Exception as e:
                logger.warning("Prophet with regressors failed for %s, fallback: %s", sku, e)
                method, fc = forecast_single_series(sku_series[["ds", "y"]], horizon_days=horizon_days)
        else:
            method, fc = forecast_single_series(sku_series[["ds", "y"]], horizon_days=horizon_days)

        train = sku_series.iloc[:-30]
        test = sku_series.iloc[-30:]
        try:
            if use_regressors and _PROPHET_AVAILABLE and 'reg' in locals():
                reg_bt = reg[reg['ds'].isin(train['ds'])].copy()
                last_reg = reg_bt.iloc[[-1]][['price', 'discount_rate']]
                future_bt = pd.DataFrame({"ds": pd.date_range(start=train["ds"].max() + pd.Timedelta(days=1), periods=len(test), freq="D")})
                future_bt = future_bt.merge(reg_bt, on="ds", how="left")
                for c in ["price", "discount_rate"]:
                    future_bt[c] = future_bt[c].ffill().bfill().fillna(float(last_reg[c].iloc[0]))
                hist_bt = train[["ds", "y"]]
                fc_bt = prophet_forecast_with_regressors(hist_bt, pd.concat([reg_bt, future_bt], ignore_index=True), ["price", "discount_rate"], horizon_days=len(test))
                pred_bt = fc_bt.tail(len(test))["yhat"].reset_index(drop=True)
                metrics = evaluate_forecast(test["y"].reset_index(drop=True), pred_bt)
            else:
                method_bt, fc_bt = forecast_single_series(train[["ds", "y"]], horizon_days=len(test))
                metrics = evaluate_forecast(test["y"].reset_index(drop=True), fc_bt["yhat"].reset_index(drop=True))
        except Exception as e:
            logger.warning("Evaluation failed for %s: %s", sku, e)
            metrics = None

        results.append(ForecastResult(sku=sku, method=method, forecast=fc, metrics=metrics))

    return results
