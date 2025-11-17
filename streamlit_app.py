import os
import pandas as pd
import numpy as np
import streamlit as st

# Paths
ROOT = os.path.dirname(__file__)
DATA_DIR = os.path.join(ROOT, 'data')
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed')

st.set_page_config(page_title='Slooze Retail Dashboard', layout='wide')
st.title('Slooze Retail Dashboard')

@st.cache_data
def load_processed():
    def try_read(name):
        path = os.path.join(PROCESSED_DIR, name)
        return pd.read_csv(path, parse_dates=['period']) if os.path.exists(path) else pd.DataFrame()
    daily = try_read('agg_sales_daily.csv')
    monthly = try_read('agg_sales_monthly.csv')
    sales = pd.read_csv(os.path.join(PROCESSED_DIR, 'clean_sales.csv'), parse_dates=['date']) if os.path.exists(os.path.join(PROCESSED_DIR, 'clean_sales.csv')) else pd.DataFrame()
    eoq = pd.read_csv(os.path.join(PROCESSED_DIR, 'eoq_rop_per_sku.csv')) if os.path.exists(os.path.join(PROCESSED_DIR, 'eoq_rop_per_sku.csv')) else pd.DataFrame()
    return sales, daily, monthly, eoq

sales, sales_daily, sales_monthly, eoq = load_processed()

if sales_daily.empty:
    st.info('No processed data found. Run the notebooks to populate data/processed/.')
else:
    # Filters
    stores = ['ALL'] + sorted(sales_daily['store_id'].dropna().astype(str).unique().tolist())
    categories = ['ALL'] + sorted(sales_daily['category'].dropna().astype(str).unique().tolist())
    col1, col2 = st.columns(2)
    with col1:
        store = st.selectbox('Store', stores, index=0)
    with col2:
        category = st.selectbox('Category', categories, index=0)

    df = sales_daily.copy()
    if store != 'ALL':
        df = df[df['store_id'] == store]
    if category != 'ALL':
        df = df[df['category'] == category]

    # KPIs
    kpi_total_units = int(df['quantity'].sum())
    kpi_total_revenue = float(df['net_sales'].sum())
    kpi_days = df['period'].nunique()
    col1, col2, col3 = st.columns(3)
    col1.metric('Units (period)', f"{kpi_total_units:,}")
    col2.metric('Revenue (period)', f"${kpi_total_revenue:,.0f}")
    col3.metric('Days', f"{kpi_days}")

    # Time-series chart
    ts = df.groupby('period')[['quantity','net_sales']].sum().reset_index()
    st.line_chart(ts.set_index('period'))

    # Top SKUs
    top_skus = df.groupby('sku')['net_sales'].sum().sort_values(ascending=False).head(20).reset_index()
    st.subheader('Top SKUs by Revenue')
    st.dataframe(top_skus)

    # EOQ/ROP table if available
    st.subheader('EOQ & ROP (if available)')
    if not eoq.empty:
        st.dataframe(eoq.sort_values('annual_demand', ascending=False).head(50))
    else:
        st.caption('Run 03_abc_eoq_rop.ipynb to generate EOQ/ROP table.')
