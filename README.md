# Slooze Retail Analytics Challenge

A production-ready data science project for inventory optimization, purchase and sales insights, and supplier performance for a multi-store wine & spirits retailer.

## Project Structure

slooze-challenge/

- data/
  - raw/ # Place raw CSVs here (sales.csv, purchases.csv, inventory.csv, suppliers.csv)
  - processed/ # Auto-generated cleaned and aggregated outputs
- notebooks/
  - 01_eda.ipynb
  - 02_forecasting.ipynb
  - 03_abc_eoq_rop.ipynb
  - 04_supplier_leadtime.ipynb
- src/
  - data_prep.py
  - forecasting.py
  - inventory_metrics.py
  - viz.py
- reports/
  - executive_summary.md
- requirements.txt
- README.md

## Data Expectations (CSV Schemas)

- sales.csv: date, store_id, sku, category, quantity, unit_price, discount(optional)
- purchases.csv: po_date, receipt_date, supplier_id, sku, quantity, unit_cost, order_id
- inventory.csv: date, store_id, sku, on_hand, on_order(optional)
- suppliers.csv: supplier_id, supplier_name

Columns are flexible; the pipeline attempts to infer and standardize common alternatives.

## Setup

1. Create and activate a Python 3.10+ environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Provide data by placing CSVs in `data/raw/`. If files are missing, notebooks will automatically generate a synthetic dataset for prototyping.

## How to Run

Open the notebooks in order:

1. 01_eda.ipynb — Clean/merge data, run EDA, and save processed outputs.
2. 02_forecasting.ipynb — Forecast demand for top SKUs (Prophet fallback to SARIMAX).
3. 03_abc_eoq_rop.ipynb — ABC classification, EOQ and ROP calculations with charts and export table.
4. 04_supplier_leadtime.ipynb — Supplier scorecard, lead-time variability, and ranking visuals.

Processed outputs are saved to `data/processed/` (cleaned tables, aggregates, forecasts, EOQ/ROP summaries).

## Outputs

- CSVs in `data/processed/`: cleaned datasets, daily/monthly aggregates, SKU forecasts, EOQ/ROP table.
- Visuals in notebooks: time-series, Pareto, heatmaps, forecast plots, ABC curves, supplier rankings.
- Executive summary: `reports/executive_summary.md`.

## Notes

- If dataset is very large, consider forecasting at category-level or sampling top 100 SKUs (knobs are exposed inside 02_forecasting.ipynb).
- Prophet requires additional system dependencies in some environments; the code will gracefully fallback to SARIMAX if Prophet isn’t available.
- EOQ/ROP parameters (ordering cost, holding rate, service level z) are configurable; defaults are business-reasonable.

## License

Internal use for Slooze.
