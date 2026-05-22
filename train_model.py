import pandas as pd
import numpy as np
import xgboost as xgb
from sqlalchemy import create_engine

# Database connection
DATABASE_URI = 'postgresql+psycopg2://quant_user:supersecretpassword@localhost:5432/stock_db'
engine = create_engine(DATABASE_URI)

def load_and_prep_data():
    print("Pulling V2 data from PostgreSQL...")
    
    prices = pd.read_sql("SELECT * FROM daily_price_action_v2", engine)
    macro = pd.read_sql("SELECT * FROM daily_macro_indicators", engine)
    
    macro_pivot = macro.pivot(index='trade_date', columns='indicator_name', values='value').reset_index()
    
    df = pd.merge(prices, macro_pivot, on='trade_date', how='left')
    df = df.sort_values(['ticker', 'trade_date'])
    
    df['next_day_close'] = df.groupby('ticker')['close_price'].shift(-1)
    
    df['target'] = np.where(
        df['next_day_close'].notna(), 
        (df['next_day_close'] > df['close_price']).astype(int), 
        np.nan
    )
    
    df = df.dropna(subset=['sma_90', 'rsi_14', 'pivot'])
    
    train_df = df.dropna(subset=['target'])
    today_df = df[df['target'].isna()].copy()
    
    return train_df, today_df

def train_and_predict(train_df, today_df):
    print(f"\nTraining XGBoost Model on {len(train_df)} historical data points...")
    
    features = [
        'close_price', 'volume', 'india_vix', 'us_10y_yield', 'usd_inr',
        'sma_3', 'sma_9', 'sma_21', 'sma_50', 'sma_90',
        'ema_3', 'ema_9', 'ema_21', 'ema_50', 'ema_90',
        'rsi_14', 'pivot', 'r1', 's1'
    ]
    
    X_train = train_df[features]
    y_train = train_df['target']
    
    model = xgb.XGBClassifier(
        n_estimators=100, 
        max_depth=4, 
        learning_rate=0.05, 
        eval_metric='logloss'
    )
    
    model.fit(X_train, y_train)
    
    print("Generating predictions for tomorrow...")
    X_today = today_df[features]
    today_df['buy_confidence_score'] = model.predict_proba(X_today)[:, 1]
    
    # Sort all predictions highest to lowest
    all_predictions = today_df.sort_values(by='buy_confidence_score', ascending=False)
    
    print("\n📊 ALL STOCK PREDICTIONS FOR TOMORROW:")
    # Using .to_string(index=False) so it prints cleanly without the random pandas row numbers
    print(all_predictions[['trade_date', 'ticker', 'close_price', 'buy_confidence_score']].to_string(index=False))
    
    confidence_threshold = 0.60
    top_signals = all_predictions[all_predictions['buy_confidence_score'] >= confidence_threshold]
    
    print(f"\n🚀 STOCKS ABOVE THRESHOLD (Confidence >= {int(confidence_threshold * 100)}%):")
    if top_signals.empty:
        print("No stocks met the confidence threshold today.")
    else:
        print(top_signals[['trade_date', 'ticker', 'close_price', 'buy_confidence_score']].to_string(index=False))

if __name__ == "__main__":
    train_data, live_data = load_and_prep_data()
    if len(train_data) > 0:
        train_and_predict(train_data, live_data)
    else:
        print("Error: Not enough data to train. Did the ingestion script run successfully?")
