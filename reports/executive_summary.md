# Executive Summary — Slooze Retail Analytics

This summary consolidates key findings and recommendations from the EDA, Forecasting, Inventory Optimization (ABC/EOQ/ROP), and Supplier Analysis.

## Key Findings (Synthetic Run)

- Data Volume:
  - 57,026 sales transactions processed across 50 SKUs and 5 stores.
- Pareto / ABC:
  - A-class SKUs: 30 | B-class: 12 | C-class: 8 (Top ~60% SKUs driving ~80% revenue concentration).
- Demand Pattern:
  - Weekend uplift (~30% higher) visible; daily series mostly low-volume with intermittent bursts.
- Lead Time:
  - Avg ~7 days across suppliers (5 suppliers); moderate std and occasional late receipts.
- Forecasting (Top 3 SKUs 14-day backtest excerpt):
  - RMSE range ≈ 2.5–3.2 units; methods used: Prophet with regressors (price, discount_rate).
- Inventory Policy:
  - EOQ computed for all 50 SKUs; safety stock scales with daily demand std and lead time.
  - ROP reflects higher buffer for volatile A-class items.

## Recommended Actions

1. Intensify focus on A-class (30 SKUs):

- Target ≥95% service level; review safety stock monthly.

2. Optimize holding vs service level:

- Run service-level sweeps (scenario notebook) to quantify carrying cost trade-offs.

3. Lead time variability mitigation:

- Engage suppliers with highest std lead time; pilot process improvements to shave ≥20%.

4. Dynamic Reorder Triggers:

- Automate ROP recalculation weekly for top 20 SKUs using latest demand variance.

5. PO Consolidation:

- For SKUs with low EOQ, bundle orders to reduce per-order cost (S) and improve fill rate.

## Next Steps

- Scenario Modeling: Execute `05_scenarios.ipynb` to quantify impact of 20% lead time reduction on safety stock & ROP.
- Forecast Enhancement: Add promotions / holiday regressors (extend data prep) for further accuracy gains.
- Dashboard: Launch `streamlit_app.py` to visualize forecasts, ABC tiers, and supplier scorecard in real time.
- Data Quality: Introduce anomaly detection for sudden demand spikes to flag potential data issues or promo events.

---

Appendix: After notebook execution, embed tables:

1. Top 10 SKUs by net sales (from `abc_by_sku.csv`).
2. Forecast metrics summary (MAPE/RMSE per SKU) from saved `forecast_*.csv` outputs.
3. Supplier scorecard (`supplier_scorecard.csv`) highlighting avg vs std lead times.
