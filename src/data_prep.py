"""
Data preparation utilities for Slooze retail analytics.

Responsibilities
- Load raw CSV datasets (sales, purchases, inventory, suppliers)
- Clean and standardize columns (dates, SKUs), remove duplicates, handle missing values
- Compute derived columns (revenue, gross_margin, lead_time)
- Aggregate daily and monthly sales per SKU and store
- Save processed datasets to data/processed/
- Provide a synthetic data generator for prototyping when raw data is unavailable

Expected raw CSV filenames in data/raw/ (configurable):
- sales.csv: date, store_id, sku, category, quantity, unit_price, discount(optional)
- purchases.csv: po_date, receipt_date, supplier_id, sku, quantity, unit_cost, order_id
- inventory.csv: date, store_id, sku, on_hand, on_order(optional)
- suppliers.csv: supplier_id, supplier_name

Python: 3.10+
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# -----------------------------------------------------------------------------
# Config dataclass
# -----------------------------------------------------------------------------
@dataclass
class RawPaths:
    raw_dir: str
    sales: str = "sales.csv"
    purchases: str = "purchases.csv"
    inventory: str = "inventory.csv"
    suppliers: str = "suppliers.csv"

    def resolve(self) -> Dict[str, str]:
        return {
            "sales": os.path.join(self.raw_dir, self.sales),
            "purchases": os.path.join(self.raw_dir, self.purchases),
            "inventory": os.path.join(self.raw_dir, self.inventory),
            "suppliers": os.path.join(self.raw_dir, self.suppliers),
        }


@dataclass
class ProcessedPaths:
    processed_dir: str

    def ensure(self) -> None:
        os.makedirs(self.processed_dir, exist_ok=True)

    def path(self, name: str) -> str:
        return os.path.join(self.processed_dir, name)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def standardize_sku(sku: str | float | int) -> str:
    """Standardize SKU formatting: uppercase, strip whitespace, normalize hyphens.
    Falls back to string conversion for non-strings.
    """
    if pd.isna(sku):
        return ""
    s = str(sku).strip().upper()
    # Replace spaces and multiple hyphens with single hyphen
    s = s.replace(" ", "-")
    while "--" in s:
        s = s.replace("--", "-")
    return s


def _read_csv_safe(path: str, parse_dates: Optional[List[str]] = None) -> pd.DataFrame:
    if not os.path.exists(path):
        logger.warning("File not found: %s", path)
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        if parse_dates:
            for col in parse_dates:
                if col in df.columns:
                    df[col] = pd.to_datetime(df[col], errors="coerce")
        return df
    except Exception as e:
        logger.exception("Failed to read %s: %s", path, e)
        return pd.DataFrame()


# -----------------------------------------------------------------------------
# Load raw datasets
# -----------------------------------------------------------------------------

def load_raw_data(paths: RawPaths) -> Dict[str, pd.DataFrame]:
    """Load raw datasets as DataFrames. Missing files return empty DataFrames.

    Returns a dict with keys: sales, purchases, inventory, suppliers
    """
    resolved = paths.resolve()
    sales = _read_csv_safe(resolved["sales"], parse_dates=["date"])
    purchases = _read_csv_safe(resolved["purchases"], parse_dates=["po_date", "receipt_date"])
    inventory = _read_csv_safe(resolved["inventory"], parse_dates=["date"])
    suppliers = _read_csv_safe(resolved["suppliers"], parse_dates=None)
    return {
        "sales": sales,
        "purchases": purchases,
        "inventory": inventory,
        "suppliers": suppliers,
    }


# -----------------------------------------------------------------------------
# Cleaning and derived features
# -----------------------------------------------------------------------------

def clean_sales(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    # Standard columns
    rename_map = {
        "store": "store_id",
        "sku_id": "sku",
        "category_name": "category",
        "qty": "quantity",
        "price": "unit_price",
    }
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)

    # Required columns presence
    for col in ["date", "store_id", "sku", "quantity", "unit_price"]:
        if col not in df.columns:
            df[col] = np.nan

    # Types and standardization
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["sku"] = df["sku"].map(standardize_sku)
    df["store_id"] = df["store_id"].astype(str)
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(float)
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce").fillna(0.0).astype(float)
    if "discount" in df.columns:
        df["discount"] = pd.to_numeric(df["discount"], errors="coerce").fillna(0.0)
    else:
        df["discount"] = 0.0

    # Derived
    df["gross_sales"] = df["quantity"] * df["unit_price"]
    df["net_sales"] = df["gross_sales"] * (1 - df["discount"].clip(lower=0, upper=1))

    # Drop duplicates and invalid dates/SKUs
    df = df.drop_duplicates()
    df = df[~df["date"].isna()]
    df = df[df["sku"] != ""]

    # Fill missing category as "UNKNOWN"
    if "category" not in df.columns:
        df["category"] = "UNKNOWN"
    df["category"] = df["category"].fillna("UNKNOWN").astype(str).str.upper()

    return df


def clean_purchases(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    rename_map = {
        "supplier": "supplier_id",
        "sku_id": "sku",
        "qty": "quantity",
        "unitprice": "unit_cost",
        "order_date": "po_date",
        "receive_date": "receipt_date",
    }
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)

    for col in ["po_date", "receipt_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    for col in ["supplier_id", "sku", "quantity", "unit_cost"]:
        if col not in df.columns:
            df[col] = np.nan

    df["supplier_id"] = df["supplier_id"].astype(str)
    df["sku"] = df["sku"].map(standardize_sku)
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(float)
    df["unit_cost"] = pd.to_numeric(df["unit_cost"], errors="coerce").fillna(0.0).astype(float)

    # Lead time in days (receipt - PO)
    if "po_date" in df.columns and "receipt_date" in df.columns:
        df["lead_time_days"] = (df["receipt_date"] - df["po_date"]).dt.days

    # Drop duplicates and invalid dates/SKUs
    df = df.drop_duplicates()
    df = df[df["sku"] != ""]
    return df


def clean_inventory(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    rename_map = {
        "store": "store_id",
        "sku_id": "sku",
        "stock_on_hand": "on_hand",
        "stock_on_order": "on_order",
    }
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)

    for col in ["date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    for col in ["store_id", "sku", "on_hand"]:
        if col not in df.columns:
            df[col] = np.nan

    df["store_id"] = df["store_id"].astype(str)
    df["sku"] = df["sku"].map(standardize_sku)
    df["on_hand"] = pd.to_numeric(df["on_hand"], errors="coerce").fillna(0).astype(float)
    if "on_order" in df.columns:
        df["on_order"] = pd.to_numeric(df["on_order"], errors="coerce").fillna(0).astype(float)
    else:
        df["on_order"] = 0.0

    df = df.drop_duplicates()
    df = df[df["sku"] != ""]
    return df


def clean_suppliers(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    if "supplier_id" not in df.columns:
        # Try some common alternate names
        for alt in ["supplier", "vendor_id", "vendor"]:
            if alt in df.columns:
                df.rename(columns={alt: "supplier_id"}, inplace=True)
                break
    df["supplier_id"] = df["supplier_id"].astype(str)
    if "supplier_name" not in df.columns:
        df["supplier_name"] = df["supplier_id"]
    df = df.drop_duplicates(subset=["supplier_id"])
    return df


# -----------------------------------------------------------------------------
# Merge and aggregates
# -----------------------------------------------------------------------------

def merge_sales_purchases(
    sales: pd.DataFrame, purchases: pd.DataFrame
) -> pd.DataFrame:
    """Merge sales with most recent unit_cost by sku (fallback to median cost).
    This helps estimate COGS when line-level cost is not present in sales.
    """
    if sales.empty:
        return sales

    sales = sales.copy()
    cost_lookup = pd.DataFrame()
    if not purchases.empty:
        # Use latest receipt cost per SKU as proxy
        purchases = purchases.sort_values("receipt_date")
        cost_lookup = purchases.groupby("sku")["unit_cost"].last().reset_index()

    if not cost_lookup.empty:
        sales = sales.merge(cost_lookup, on="sku", how="left")
    else:
        sales["unit_cost"] = np.nan

    # Impute missing costs by SKU median or global median
    if sales["unit_cost"].isna().any():
        sku_med = sales.groupby("sku")["unit_cost"].transform(lambda s: s.fillna(s.median()))
        global_med = sales["unit_cost"].median()
        sales["unit_cost"] = sales["unit_cost"].fillna(sku_med).fillna(global_med).fillna(0.0)

    sales["cogs_est"] = sales["quantity"] * sales["unit_cost"]
    sales["gross_margin"] = sales["net_sales"] - sales["cogs_est"]
    return sales


def aggregate_sales(
    sales: pd.DataFrame,
    freq: str = "D",
    by: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Aggregate sales at given frequency (D, W, M) grouped by provided keys.
    Default groups: ["store_id", "sku"].
    """
    if sales.empty:
        return sales
    if by is None:
        by = ["store_id", "sku"]

    df = sales.copy()
    df = df.set_index("date").groupby(by + [pd.Grouper(freq=freq)])[["quantity", "gross_sales", "net_sales"]].sum().reset_index()
    df.rename(columns={"date": "period"}, inplace=True)
    return df


# -----------------------------------------------------------------------------
# Save processed
# -----------------------------------------------------------------------------

def save_processed(
    processed: ProcessedPaths,
    cleaned: Dict[str, pd.DataFrame],
    aggregates: Dict[str, pd.DataFrame],
) -> None:
    processed.ensure()
    # Save cleaned
    for name, df in cleaned.items():
        df.to_csv(processed.path(f"clean_{name}.csv"), index=False)
    # Save aggregates
    for name, df in aggregates.items():
        df.to_csv(processed.path(f"agg_{name}.csv"), index=False)


# -----------------------------------------------------------------------------
# Synthetic data generator (optional, for prototyping)
# -----------------------------------------------------------------------------

def generate_sample_data(
    raw_dir: str,
    n_skus: int = 50,
    n_stores: int = 5,
    start: str = "2023-01-01",
    end: str = "2024-12-31",
    random_state: int = 42,
) -> None:
    """Generate synthetic but realistic sample datasets under data/raw/.
    Creates: sales.csv, purchases.csv, inventory.csv, suppliers.csv
    """
    rng = np.random.default_rng(random_state)
    os.makedirs(raw_dir, exist_ok=True)

    dates = pd.date_range(start, end, freq="D")
    stores = [f"STORE-{i+1}" for i in range(n_stores)]
    categories = ["WINE", "SPIRITS", "BEER", "NON-ALCOHOL", "ACCESSORY"]
    skus = [f"SKU-{i+1:04d}" for i in range(n_skus)]
    sku_cat = {s: rng.choice(categories, 1)[0] for s in skus}

    # Suppliers
    n_suppliers = max(5, n_skus // 10)
    suppliers = pd.DataFrame({
        "supplier_id": [f"SUP-{i+1:03d}" for i in range(n_suppliers)],
        "supplier_name": [f"Supplier {i+1}" for i in range(n_suppliers)],
    })

    # Base prices and costs per SKU
    base_price = {s: float(rng.uniform(8, 80)) for s in skus}
    base_cost = {s: round(base_price[s] * rng.uniform(0.5, 0.8), 2) for s in skus}

    # Sales
    sales_rows = []
    for d in dates:
        dow = d.dayofweek
        seasonality = 1.0 + (0.3 if dow >= 4 else 0.0)  # weekend uplift
        for store in stores:
            # sample subset of skus active
            active_skus = rng.choice(skus, size=rng.integers(n_skus//4, n_skus//2), replace=False)
            for sku in active_skus:
                q = max(0, int(rng.poisson(2)))
                if q == 0:
                    continue
                price = round(base_price[sku] * rng.uniform(0.9, 1.1), 2)
                disc = float(max(0.0, min(0.3, rng.normal(0.05, 0.05)))) if rng.random() < 0.2 else 0.0
                sales_rows.append({
                    "date": d,
                    "store_id": store,
                    "sku": sku,
                    "category": sku_cat[sku],
                    "quantity": int(q * seasonality),
                    "unit_price": price,
                    "discount": disc,
                })
    sales = pd.DataFrame(sales_rows)

    # Purchases and lead times
    purchase_rows = []
    for sku in skus:
        supplier = rng.choice(suppliers["supplier_id"].tolist())
        for _ in range(rng.integers(6, 14)):
            po_date = pd.to_datetime(rng.choice(dates[:-7]))
            lt = int(max(1, rng.normal(7, 3)))  # avg 7 days
            receipt_date = po_date + pd.Timedelta(days=lt + (rng.random() < 0.2) * rng.integers(1, 5))
            qty = int(max(1, rng.normal(60, 25)))
            cost = round(base_cost[sku] * rng.uniform(0.95, 1.05), 2)
            purchase_rows.append({
                "order_id": f"PO-{sku}-{po_date.strftime('%Y%m%d')}-{rng.integers(1000,9999)}",
                "po_date": po_date,
                "receipt_date": receipt_date,
                "supplier_id": supplier,
                "sku": sku,
                "quantity": qty,
                "unit_cost": cost,
            })
    purchases = pd.DataFrame(purchase_rows)

    # Inventory snapshots (weekly)
    inv_rows = []
    inv_dates = pd.date_range(start, end, freq="7D")
    for d in inv_dates:
        for store in stores:
            for sku in rng.choice(skus, size=n_skus//2, replace=False):
                on_hand = int(max(0, rng.normal(80, 30)))
                on_order = int(max(0, rng.normal(20, 10))) if rng.random() < 0.5 else 0
                inv_rows.append({
                    "date": d,
                    "store_id": store,
                    "sku": sku,
                    "on_hand": on_hand,
                    "on_order": on_order,
                })
    inventory = pd.DataFrame(inv_rows)

    # Save
    sales.to_csv(os.path.join(raw_dir, "sales.csv"), index=False)
    purchases.to_csv(os.path.join(raw_dir, "purchases.csv"), index=False)
    inventory.to_csv(os.path.join(raw_dir, "inventory.csv"), index=False)
    suppliers.to_csv(os.path.join(raw_dir, "suppliers.csv"), index=False)

    logger.info("Synthetic data generated at %s", raw_dir)


# -----------------------------------------------------------------------------
# Orchestrator
# -----------------------------------------------------------------------------

def prepare_and_save(
    raw_paths: RawPaths,
    processed_paths: ProcessedPaths,
    generate_if_missing: bool = True,
) -> Dict[str, pd.DataFrame]:
    """End-to-end: load raw, clean, derive, aggregate, and save processed files.

    Returns a dict with cleaned DataFrames and aggregates for downstream use.
    """
    resolved = raw_paths.resolve()
    # If critical files missing, optionally generate sample data
    critical = [resolved["sales"], resolved["purchases"], resolved["suppliers"]]
    if generate_if_missing and any(not os.path.exists(p) for p in critical):
        logger.warning("Some raw files missing. Generating synthetic sample data...")
        generate_sample_data(raw_paths.raw_dir)

    raw = load_raw_data(raw_paths)

    sales = clean_sales(raw["sales"])
    purchases = clean_purchases(raw["purchases"])
    inventory = clean_inventory(raw["inventory"])
    suppliers = clean_suppliers(raw["suppliers"])

    sales = merge_sales_purchases(sales, purchases)

    # Aggregations
    agg_daily = aggregate_sales(sales, freq="D", by=["store_id", "sku", "category"]) if not sales.empty else pd.DataFrame()
    agg_monthly = aggregate_sales(sales, freq="M", by=["store_id", "sku", "category"]) if not sales.empty else pd.DataFrame()

    cleaned = {
        "sales": sales,
        "purchases": purchases,
        "inventory": inventory,
        "suppliers": suppliers,
    }
    aggregates = {
        "sales_daily": agg_daily,
        "sales_monthly": agg_monthly,
    }

    save_processed(processed_paths, cleaned, aggregates)

    return {
        **cleaned,
        **aggregates,
    }
