"""
Prepare datasets for forecasting models
Creates clean, feature-engineered datasets for:
1. Daily volume forecast
2. Product-specific forecast
"""

import sys
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.database.models import DatabaseManager
from src.utils.config import settings

print("=" * 80)
print("PREPARING FORECASTING DATASETS")
print("=" * 80)

# Initialize
db_manager = DatabaseManager(settings.database_path)
session = db_manager.get_session()

try:
    from src.database.models import Return
    
    # =========================================================================
    # DATASET 1: DAILY VOLUME FORECAST
    # =========================================================================
    print("\n[DATASET 1] Daily Volume Forecast")
    print("-" * 80)
    
    # Get all returns (ONLY sample data period)
    cutoff_date = '2025-03-31'  # Only use sample data, exclude test data
    all_returns = session.query(Return).filter(Return.date <= cutoff_date).all()
    data = pd.DataFrame([r.to_dict() for r in all_returns])
    data['date'] = pd.to_datetime(data['date'])
    
    print(f"Total returns in database: {len(data)}")
    print(f"Date range: {data['date'].min()} to {data['date'].max()}")
    print(f"Using only sample data period (until {cutoff_date})")
    
    # Aggregate by date
    daily_volume = data.groupby('date').agg({
        'order_id': 'count',  # Total returns per day
        'cost': 'sum'          # Total cost per day
    }).reset_index()
    daily_volume.columns = ['date', 'return_count', 'total_cost']
    
    # Fill missing dates with 0
    date_range = pd.date_range(
        start=daily_volume['date'].min(),
        end=daily_volume['date'].max(),
        freq='D'
    )
    daily_volume = daily_volume.set_index('date').reindex(date_range, fill_value=0).reset_index()
    daily_volume.columns = ['date', 'return_count', 'total_cost']
    
    # ===== DATA CLEANING =====
    
    # 1. Remove outliers (IQR method)
    Q1 = daily_volume['return_count'].quantile(0.25)
    Q3 = daily_volume['return_count'].quantile(0.75)
    IQR = Q3 - Q1
    daily_volume['is_outlier'] = (
        (daily_volume['return_count'] < Q1 - 1.5 * IQR) | 
        (daily_volume['return_count'] > Q3 + 1.5 * IQR)
    )
    
    outlier_count = daily_volume['is_outlier'].sum()
    print(f"Outliers detected: {outlier_count}")
    
    # ===== FEATURE ENGINEERING =====
    
    # Temporal features
    daily_volume['day_of_week'] = daily_volume['date'].dt.dayofweek
    daily_volume['is_weekend'] = daily_volume['day_of_week'].isin([5, 6]).astype(int)
    daily_volume['month'] = daily_volume['date'].dt.month
    daily_volume['day_of_month'] = daily_volume['date'].dt.day
    daily_volume['week_of_year'] = daily_volume['date'].dt.isocalendar().week
    
    # Lag features
    daily_volume['lag_1'] = daily_volume['return_count'].shift(1)
    daily_volume['lag_7'] = daily_volume['return_count'].shift(7)
    daily_volume['lag_14'] = daily_volume['return_count'].shift(14)
    
    # Moving averages
    daily_volume['ma_3'] = daily_volume['return_count'].rolling(window=3, min_periods=1).mean()
    daily_volume['ma_7'] = daily_volume['return_count'].rolling(window=7, min_periods=1).mean()
    daily_volume['ma_14'] = daily_volume['return_count'].rolling(window=14, min_periods=1).mean()
    daily_volume['ma_30'] = daily_volume['return_count'].rolling(window=30, min_periods=1).mean()
    
    # Trend features
    daily_volume['trend_3d'] = daily_volume['return_count'].diff(3)
    daily_volume['trend_7d'] = daily_volume['return_count'].diff(7)
    
    # Rolling std (volatility)
    daily_volume['std_7d'] = daily_volume['return_count'].rolling(window=7, min_periods=1).std()
    
    # Save dataset
    daily_volume.to_csv('data/daily_volume_forecast.csv', index=False)
    print(f"✅ Saved: data/daily_volume_forecast.csv ({len(daily_volume)} rows, {len(daily_volume.columns)} features)")
    
    # Display sample
    print("\nSample features (last 5 days):")
    print(daily_volume[['date', 'return_count', 'ma_7', 'trend_7d', 'is_weekend']].tail(5).to_string(index=False))
    
    # =========================================================================
    # DATASET 2: PRODUCT-SPECIFIC FORECAST
    # =========================================================================
    print("\n" + "=" * 80)
    print("[DATASET 2] Product-Specific Forecast")
    print("-" * 80)
    
    # Get product list
    products = data['product'].unique()
    print(f"Unique products: {len(products)}")
    print(f"Products: {', '.join(products[:10])}")
    
    # Create product-level daily aggregation
    product_daily = data.groupby(['date', 'product']).agg({
        'order_id': 'count',
        'cost': 'sum'
    }).reset_index()
    product_daily.columns = ['date', 'product', 'return_count', 'total_cost']
    
    # Fill missing date-product combinations with 0
    all_dates = pd.date_range(
        start=product_daily['date'].min(),
        end=product_daily['date'].max(),
        freq='D'
    )
    
    product_datasets = []
    
    for product in products:
        # Filter for this product
        product_data = product_daily[product_daily['product'] == product].copy()
        
        # Drop product column temporarily for reindex
        product_data = product_data.drop('product', axis=1)
        
        # Reindex to fill missing dates
        product_data = product_data.set_index('date').reindex(all_dates, fill_value=0).reset_index()
        product_data.columns = ['date', 'return_count', 'total_cost']
        
        # Add product column back
        product_data['product'] = product
        
        # Only add features if enough data
        if len(product_data) >= 7:
            # Temporal features
            product_data['day_of_week'] = product_data['date'].dt.dayofweek
            product_data['month'] = product_data['date'].dt.month
            
            # Lag features
            product_data['lag_7'] = product_data['return_count'].shift(7)
            product_data['lag_14'] = product_data['return_count'].shift(14)
            
            # Moving averages
            product_data['ma_7'] = product_data['return_count'].rolling(window=7, min_periods=1).mean()
            product_data['ma_14'] = product_data['return_count'].rolling(window=14, min_periods=1).mean()
            
            # Product return rate (returns per day)
            total_days = (product_data['date'].max() - product_data['date'].min()).days + 1
            product_data['return_rate'] = product_data['return_count'].sum() / total_days
            
            product_datasets.append(product_data)
    
    # Combine all products
    product_forecast_data = pd.concat(product_datasets, ignore_index=True)
    
    # Save dataset
    product_forecast_data.to_csv('data/product_forecast.csv', index=False)
    print(f"✅ Saved: data/product_forecast.csv ({len(product_forecast_data)} rows)")
    
    # Display summary by product
    print("\nProduct summary:")
    product_summary = product_forecast_data.groupby('product').agg({
        'return_count': ['sum', 'mean'],
        'date': 'count'
    }).round(2)
    product_summary.columns = ['Total Returns', 'Avg Daily', 'Days']
    print(product_summary.head(10).to_string())
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 80)
    print("DATASET PREPARATION SUMMARY")
    print("=" * 80)
    
    print(f"""
Dataset 1: Daily Volume
  - File: data/daily_volume_forecast.csv
  - Rows: {len(daily_volume)}
  - Features: {len(daily_volume.columns)}
  - Target: return_count
  - Features: temporal, lag, MA, trend
  
Dataset 2: Product-Specific
  - File: data/product_forecast.csv
  - Rows: {len(product_forecast_data)}
  - Products: {len(products)}
  - Features: temporal, lag, MA, return_rate
  - Target: return_count per product
  
✅ Both datasets ready for forecasting!
""")
    
    print("=" * 80)
    
finally:
    session.close()
