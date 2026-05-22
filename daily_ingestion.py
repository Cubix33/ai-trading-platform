import pandas as pd
import numpy as np
import yfinance as yf
from sqlalchemy import create_engine, text, MetaData, Table
from sqlalchemy.dialects.postgresql import insert
import datetime

# Pre-configured Database URI
DATABASE_URI = 'postgresql+psycopg2://quant_user:supersecretpassword@localhost:5432/stock_db'
engine = create_engine(DATABASE_URI)

# Tickers
NIFTY_100 = ['RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'ICICIBANK.NS', 'INFY.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'ITC.NS', 'KOTAKBANK.NS'] 
MACRO_TICKERS = {'^INDIAVIX': 'india_vix', '^TNX': 'us_10y_yield', 'INR=X': 'usd_inr'}

# Pulling 120 days to ensure we have enough history for the 90-day EMA
start_date = (datetime.datetime.today() - datetime.timedelta(days=730)).strftime('%Y-%m-%d')

def create_tables_if_not_exist():
    with engine.begin() as conn:
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS daily_price_action_v2 (
            id SERIAL PRIMARY KEY, trade_date DATE NOT NULL, ticker VARCHAR(20) NOT NULL,
            open_price NUMERIC, high_price NUMERIC, low_price NUMERIC, close_price NUMERIC, volume BIGINT,
            sma_3 NUMERIC, sma_9 NUMERIC, sma_21 NUMERIC, sma_50 NUMERIC, sma_90 NUMERIC,
            ema_3 NUMERIC, ema_9 NUMERIC, ema_21 NUMERIC, ema_50 NUMERIC, ema_90 NUMERIC,
            rsi_14 NUMERIC, pivot NUMERIC, r1 NUMERIC, s1 NUMERIC,
            UNIQUE(trade_date, ticker)
        );
        CREATE TABLE IF NOT EXISTS daily_macro_indicators (
            id SERIAL PRIMARY KEY, trade_date DATE NOT NULL, indicator_name VARCHAR(50) NOT NULL, value NUMERIC,
            UNIQUE(trade_date, indicator_name)
        );
        """))

def clean_records_for_postgres(records):
    clean_records = []
    for r in records:
        clean_row = {}
        for k, v in r.items():
            # Safely handle NaNs for PostgreSQL
            if pd.isna(v):
                clean_row[k] = None
            else:
                clean_row[k] = v
        clean_records.append(clean_row)
    return clean_records

def fetch_and_store_stocks():
    print("Fetching 120 days of Nifty 100 data...")
    df_raw = yf.download(NIFTY_100, start=start_date, group_by='ticker')
    
    records_list = []
    for ticker in NIFTY_100:
        if ticker in df_raw.columns.levels[0]:
            t_df = df_raw[ticker].dropna().copy()
            t_df['ticker'] = ticker
            t_df['trade_date'] = t_df.index.date
            records_list.append(t_df)
            
    df = pd.concat(records_list)
    df = df.rename(columns={
        'Open': 'open_price', 'High': 'high_price', 'Low': 'low_price', 
        'Close': 'close_price', 'Volume': 'volume'
    })
    
    print("Calculating Technical Indicators Natively...")
    df = df.sort_values(['ticker', 'trade_date'])

    # 1. Native SMAs & EMAs
    for length in [3, 9, 21, 50, 90]:
        df[f'sma_{length}'] = df.groupby('ticker')['close_price'].transform(lambda x: x.rolling(window=length).mean())
        df[f'ema_{length}'] = df.groupby('ticker')['close_price'].transform(lambda x: x.ewm(span=length, adjust=False).mean())
        
    # 2. Native RSI (14-day)
    delta = df.groupby('ticker')['close_price'].diff()
    gains = delta.where(delta > 0, 0.0)
    losses = -delta.where(delta < 0, 0.0)
    
    avg_gain = gains.groupby(df['ticker']).transform(lambda x: x.ewm(com=13, min_periods=14).mean())
    avg_loss = losses.groupby(df['ticker']).transform(lambda x: x.ewm(com=13, min_periods=14).mean())
    rs = avg_gain / avg_loss
    df['rsi_14'] = 100 - (100 / (1 + rs))
    
    # 3. Native Pivot Points
    df['prev_high'] = df.groupby('ticker')['high_price'].shift(1)
    df['prev_low'] = df.groupby('ticker')['low_price'].shift(1)
    df['prev_close'] = df.groupby('ticker')['close_price'].shift(1)

    df['pivot'] = (df['prev_high'] + df['prev_low'] + df['prev_close']) / 3
    df['r1'] = (2 * df['pivot']) - df['prev_low']
    df['s1'] = (2 * df['pivot']) - df['prev_high']
    
    df = df.drop(columns=['prev_high', 'prev_low', 'prev_close', 'Adj Close'], errors='ignore')
    
    records = df.to_dict(orient='records')
    records = clean_records_for_postgres(records)
    
    upsert_to_postgres(records, 'daily_price_action_v2', ['trade_date', 'ticker'])

def fetch_and_store_macro():
    print("Fetching Macro Data...")
    records = []
    for symbol, name in MACRO_TICKERS.items():
        data = yf.download(symbol, start=start_date)
        for index, row in data.iterrows():
            records.append({
                'trade_date': index.date(), 'indicator_name': name, 'value': float(row['Close'])
            })
    upsert_to_postgres(records, 'daily_macro_indicators', ['trade_date', 'indicator_name'])

def upsert_to_postgres(records, table_name, unique_cols):
    if not records:
        return
    
    metadata = MetaData()
    target_table = Table(table_name, metadata, autoload_with=engine)
    
    with engine.begin() as conn:
        for row in records:
            stmt = insert(target_table).values(**row)
            update_dict = {c.name: c for c in stmt.excluded if c.name not in unique_cols}
            conn.execute(stmt.on_conflict_do_update(index_elements=unique_cols, set_=update_dict))
            
    print(f"Successfully upserted {len(records)} rows to {table_name}.")

if __name__ == "__main__":
    create_tables_if_not_exist()
    fetch_and_store_stocks()
    fetch_and_store_macro()
    print("Daily V2 pipeline complete.")
