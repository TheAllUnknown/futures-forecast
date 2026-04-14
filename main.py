"""
Soybean Futures Price Forecasting System
Main entry point for model selection, training, forecasting, and report generation

Usage:
    python main.py
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings('ignore')

# Import required libraries
import akshare as ak
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error

# Import report generator
from report_gen import ProcurementReportGenerator


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_futures_data(symbol, years_back=2):
    """Load futures data from AKShare"""
    print(f"\n📡 Fetching {symbol} futures data...")
    
    try:
        df = ak.futures_zh_daily_sina(symbol=symbol)
        df['date'] = pd.to_datetime(df['date'])
        
        cutoff_date = pd.Timestamp.now() - pd.DateOffset(years=years_back)
        df = df[df['date'] >= cutoff_date].reset_index(drop=True)
        
        price_series = df.set_index('date')['close'].sort_index()
        
        print(f"   ✅ {len(price_series)} days of data")
        print(f"   📅 {price_series.index[0].date()} to {price_series.index[-1].date()}")
        print(f"   💰 Latest price: {price_series.iloc[-1]:.1f} CNY/ton")
        
        return price_series
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        return None


def grid_search_rolling(train_data, window, p_range, d_range, q_range, horizon=5):
    """
    Rolling window grid search for a given training window
    Returns best (p,d,q) and best MAE
    """
    best_mae = float('inf')
    best_order = None
    n = len(train_data)
    
    for p in p_range:
        for d in d_range:
            for q in q_range:
                errors = []
                
                for start_idx in range(window, n - horizon, horizon):
                    train = train_data.iloc[start_idx - window:start_idx]
                    test = train_data.iloc[start_idx:start_idx + horizon]
                    
                    try:
                        model = ARIMA(train, order=(p, d, q))
                        fitted = model.fit()
                        forecast = fitted.forecast(steps=horizon)
                        mae = mean_absolute_error(test.values, forecast)
                        errors.append(mae)
                    except:
                        continue
                
                if errors:
                    avg_mae = np.mean(errors)
                    if avg_mae < best_mae:
                        best_mae = avg_mae
                        best_order = (p, d, q)
    
    return best_order, best_mae


def find_optimal_config(train_data, train_windows, p_range, d_range, q_range, horizon=5):
    """Find optimal training window and ARIMA order using rolling validation"""
    print("\n🔍 Running grid search...")
    
    best_config = None
    best_mae = float('inf')
    
    for window in train_windows:
        print(f"   Testing window={window} days...")
        order, mae = grid_search_rolling(train_data, window, p_range, d_range, q_range, horizon)
        
        if order and mae < best_mae:
            best_mae = mae
            best_config = (window, order[0], order[1], order[2])
            print(f"      ✨ Best so far: window={window}, ARIMA{order}, MAE={mae:.2f}")
    
    return best_config, best_mae


def save_model(model, config, symbol):
    """Save model and config to models folder"""
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / f"{symbol}_model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    config_path = models_dir / f"{symbol}_config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)
    
    print(f"\n💾 Model saved to {model_path}")
    print(f"💾 Config saved to {config_path}")
    
    return model_path, config_path


def load_existing_model(symbol):
    """Load existing model and config from models folder"""
    models_dir = Path("models")
    model_path = models_dir / f"{symbol}_model.pkl"
    config_path = models_dir / f"{symbol}_config.json"
    
    if not model_path.exists() or not config_path.exists():
        return None, None
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    print(f"\n📂 Found existing model for {symbol}")
    print(f"   Saved on: {config['save_date']}")
    print(f"   Training window: {config['training_window']} days")
    print(f"   ARIMA order: {tuple(config['order'])}")
    print(f"   Validation MAE: {config['validation_mae']:.2f}")
    
    return model, config


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():
    print("\n" + "=" * 70)
    print("🌾 FUTURES FORECASTING SYSTEM")
    print("=" * 70)
    
    # ============================================================
    # STEP 1: Get symbol from user
    # ============================================================
    print("\n📋 Available symbols:")
    print("   A0  - Soybean (豆一)")
    print("   RB0 - Rebar (螺纹钢)")
    print("   PP0 - Polypropylene (聚丙烯)")
    print("   WH0 - Wheat (强麦)")
    print("   M0  - Soybean Meal (豆粕)")
    print("   C0  - Corn (玉米)")
    print("   for more symbols refer to https://akshare.akfamily.xyz/data/futures/futures.html")
    
    symbol = input("\n👉 Enter symbol (default: A0): ").strip().upper()
    if not symbol:
        symbol = "A0"
    
    # ============================================================
    # STEP 2: Load data (always needed)
    # ============================================================
    price_series = load_futures_data(symbol, years_back=2)
    if price_series is None:
        print("❌ Cannot proceed without data. Exiting.")
        return
    
    # ============================================================
    # STEP 3: Check for existing model and decide action
    # ============================================================
    existing_model, existing_config = load_existing_model(symbol)
    
    use_existing = False
    inherit_params = False
    do_training = True
    
    if existing_model:
        print("\n" + "-" * 50)
        response = input("❓ Use existing model for prediction? (y/n): ").strip().lower()
        
        if response == 'y':
            # use existing model
            use_existing = True
            do_training = False
            print("\n✅ Using existing model for forecast...")
        else:
            # retrain but inherit hyperparameters
            response2 = input("❓ Inherit hyperparameters from existing model? (y/n): ").strip().lower()
            if response2 == 'y':
                inherit_params = True
                print("\n📋 Will retrain using inherited hyperparameters...")
            else:
                print("\n🔍 Will perform full grid search for new hyperparameters...")
    
    # ============================================================
    # STEP 4: Train model if needed
    # ============================================================
    if do_training:
        print("\n" + "=" * 70)
        print("🔧 MODEL TRAINING PHASE")
        print("=" * 70)
        
        train_data = price_series
        print(f"📊 Training data: {len(train_data)} days")
        
        if inherit_params and existing_config:
            window = existing_config['training_window']
            p, d, q = existing_config['order']
            print(f"\n📋 Using inherited hyperparameters:")
            print(f"   Training window: {window} days")
            print(f"   ARIMA order: ({p}, {d}, {q})")
            
            # rolling validation to estimate MAE 
            validation_mae = None
            errors = []
            n = len(train_data)
            horizon = 5
            
            for start_idx in range(window, n - horizon, horizon):
                train = train_data.iloc[start_idx - window:start_idx]
                test = train_data.iloc[start_idx:start_idx + horizon]
                try:
                    m = ARIMA(train, order=(p, d, q)).fit()
                    fcast = m.forecast(steps=horizon)
                    mae = mean_absolute_error(test.values, fcast)
                    errors.append(mae)
                except:
                    continue
            
            if errors:
                validation_mae = np.mean(errors)
                print(f"   Validation MAE: {validation_mae:.2f}")
            


            training_data = price_series.iloc[-window:]
            model = ARIMA(training_data, order=(p, d, q))
            trained_model = model.fit()
            
            config_info = {
                'training_window': window,
                'order': [p, d, q],
                'validation_mae': validation_mae if validation_mae else existing_config.get('validation_mae', 0),
                'save_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'symbol': symbol
            }
            
        else:
            # a full grid search to find optimal hyperparameters
            train_windows = [90, 120, 150]
            p_range = range(0, 4)
            d_range = [1, 2]
            q_range = range(0, 4)
            horizon = 5
            print('doing grid search for optimal hyperparameters...')
            best_config, best_mae = find_optimal_config(
                train_data, train_windows, p_range, d_range, q_range, horizon
            )
            
            if best_config is None:
                print("❌ Grid search failed. Using defaults.")
                best_config = (120, 2, 1, 2)
                best_mae = 50.0
            
            window, p, d, q = best_config
            
            print(f"\n✅ OPTIMAL CONFIGURATION:")
            print(f"   Training window: {window} days")
            print(f"   ARIMA order: ({p}, {d}, {q})")
            print(f"   Validation MAE: {best_mae:.2f}")
            
            training_data = price_series.iloc[-window:]
            model = ARIMA(training_data, order=(p, d, q))
            trained_model = model.fit()
            
            config_info = {
                'training_window': window,
                'order': [p, d, q],
                'validation_mae': best_mae,
                'save_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'symbol': symbol
            }
            

            save_model(trained_model, config_info, symbol)
    
    else:

        trained_model = existing_model
        config_info = existing_config
    
    # ============================================================
    # STEP 5: Generate report
    # ============================================================
    print("\n" + "=" * 70)
    print("📋 GENERATING REPORT")
    print("=" * 70)
    
    report = ProcurementReportGenerator(
        price_series=price_series,
        symbol=symbol,
        trained_model=trained_model,
        model_config=config_info
    )
    
    report.generate_all()
    
    print("\n" + "=" * 70)
    print("✅ ALL DONE!")
    print("=" * 70)


if __name__ == "__main__":
    main()