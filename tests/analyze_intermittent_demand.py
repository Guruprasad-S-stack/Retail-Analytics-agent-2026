"""
Analyze Intermittent Demand Pattern in Returns Data
Look for conditional dependencies and patterns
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
print("INTERMITTENT DEMAND ANALYSIS")
print("=" * 80)

# Initialize DB
db_manager = DatabaseManager(settings.database_path)
session = db_manager.get_session()

try:
    from src.database.models import Return
    
    # Get all returns up to March 31, 2025
    results = session.query(Return).filter(Return.date <= '2025-03-31').all()
    
    if not results:
        print("No data found!")
        sys.exit(1)
    
    # Create dataframe
    data = pd.DataFrame([r.to_dict() for r in results])
    data['date'] = pd.to_datetime(data['date'])
    
    # Aggregate by date
    daily = data.groupby('date').size().reset_index(name='count')
    
    # Fill missing dates with 0
    date_range = pd.date_range(daily['date'].min(), daily['date'].max(), freq='D')
    daily = daily.set_index('date').reindex(date_range, fill_value=0).reset_index()
    daily.columns = ['date', 'count']
    
    # Add temporal features
    daily['day_of_week'] = daily['date'].dt.dayofweek  # 0=Mon, 6=Sun
    daily['day_name'] = daily['date'].dt.day_name()
    daily['week'] = daily['date'].dt.isocalendar().week
    daily['is_weekend'] = daily['day_of_week'].isin([5, 6]).astype(int)
    daily['has_demand'] = (daily['count'] > 0).astype(int)
    
    print(f"\n📊 **BASIC STATISTICS** ({len(daily)} days)")
    print("-" * 80)
    print(f"Total returns: {daily['count'].sum()}")
    print(f"Days with returns: {daily['has_demand'].sum()} ({daily['has_demand'].mean()*100:.1f}%)")
    print(f"Days with zero returns: {(1-daily['has_demand']).sum()} ({(1-daily['has_demand'].mean())*100:.1f}%)")
    print(f"\nMean daily returns (all days): {daily['count'].mean():.2f}")
    print(f"Mean daily returns (non-zero only): {daily[daily['count']>0]['count'].mean():.2f}")
    print(f"Max daily returns: {daily['count'].max()}")
    
    # Zero vs Non-zero distribution
    print(f"\n📈 **DEMAND DISTRIBUTION**")
    print("-" * 80)
    value_counts = daily['count'].value_counts().sort_index()
    for val, cnt in value_counts.items():
        pct = cnt/len(daily)*100
        bar = "█" * int(pct/2)
        print(f"{val} returns: {cnt:3d} days ({pct:5.1f}%) {bar}")
    
    # Day of week analysis
    print(f"\n📅 **DAY OF WEEK PATTERNS**")
    print("-" * 80)
    dow_stats = daily.groupby('day_name').agg({
        'has_demand': 'mean',
        'count': ['mean', 'sum']
    }).round(3)
    dow_stats.columns = ['P(demand)', 'Avg returns', 'Total returns']
    # Reorder to Mon-Sun
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    dow_stats = dow_stats.reindex([d for d in day_order if d in dow_stats.index])
    print(dow_stats.to_string())
    
    # Weekend vs Weekday
    print(f"\n🏢 **WEEKEND vs WEEKDAY**")
    print("-" * 80)
    weekend_stats = daily.groupby('is_weekend').agg({
        'has_demand': 'mean',
        'count': 'mean'
    }).round(3)
    weekend_stats.index = ['Weekday', 'Weekend']
    weekend_stats.columns = ['P(demand)', 'Avg returns']
    print(weekend_stats.to_string())
    
    # Clustering analysis - look at consecutive zeros
    print(f"\n🔗 **CLUSTERING ANALYSIS**")
    print("-" * 80)
    
    # Calculate runs of zeros
    daily['zero_run'] = (daily['count'] == 0).astype(int)
    daily['run_id'] = (daily['zero_run'] != daily['zero_run'].shift()).cumsum()
    zero_runs = daily[daily['zero_run'] == 1].groupby('run_id').size()
    
    print(f"Average consecutive zero days: {zero_runs.mean():.1f}")
    print(f"Max consecutive zero days: {zero_runs.max()}")
    print(f"Min consecutive zero days: {zero_runs.min()}")
    
    # Inter-arrival time (time between returns)
    print(f"\n⏰ **INTER-ARRIVAL TIME** (days between returns)")
    print("-" * 80)
    demand_dates = daily[daily['has_demand'] == 1]['date']
    inter_arrival = demand_dates.diff().dt.days.dropna()
    
    print(f"Mean: {inter_arrival.mean():.1f} days")
    print(f"Median: {inter_arrival.median():.1f} days")
    print(f"Std: {inter_arrival.std():.1f} days")
    print(f"Min: {inter_arrival.min()} days")
    print(f"Max: {inter_arrival.max()} days")
    
    # Look for autocorrelation - does yesterday's demand predict today's?
    print(f"\n🔄 **AUTOCORRELATION** (does yesterday predict today?)")
    print("-" * 80)
    daily['lag_1_demand'] = daily['has_demand'].shift(1)
    daily['lag_1_count'] = daily['count'].shift(1)
    
    # Conditional probability: P(demand today | demand yesterday)
    mask_demand_yesterday = daily['lag_1_demand'] == 1
    mask_no_demand_yesterday = daily['lag_1_demand'] == 0
    
    p_demand_given_demand = daily[mask_demand_yesterday]['has_demand'].mean()
    p_demand_given_no_demand = daily[mask_no_demand_yesterday]['has_demand'].mean()
    p_demand_unconditional = daily['has_demand'].mean()
    
    print(f"P(demand today | demand yesterday)    = {p_demand_given_demand:.3f}")
    print(f"P(demand today | NO demand yesterday) = {p_demand_given_no_demand:.3f}")
    print(f"P(demand today) unconditional         = {p_demand_unconditional:.3f}")
    
    if abs(p_demand_given_demand - p_demand_unconditional) > 0.05:
        print("\n⚠️  **DEPENDENCY DETECTED!** Yesterday's demand affects today's probability")
    else:
        print("\n✅ Looks fairly independent (weak autocorrelation)")
    
    # Time trend
    print(f"\n📈 **TEMPORAL TREND**")
    print("-" * 80)
    daily['period'] = pd.cut(daily.index, bins=3, labels=['Early', 'Middle', 'Late'])
    trend_stats = daily.groupby('period').agg({
        'has_demand': 'mean',
        'count': 'mean'
    }).round(3)
    trend_stats.columns = ['P(demand)', 'Avg returns']
    print(trend_stats.to_string())
    
    # RECOMMENDATIONS
    print(f"\n" + "=" * 80)
    print("💡 **RECOMMENDATIONS**")
    print("=" * 80)
    
    # Assess conditional dependency
    has_dow_effect = dow_stats['P(demand)'].std() > 0.05
    has_lag_effect = abs(p_demand_given_demand - p_demand_unconditional) > 0.05
    has_trend = trend_stats['P(demand)'].std() > 0.05
    
    if has_dow_effect:
        print("✅ Day-of-week affects demand probability")
    if has_lag_effect:
        print("✅ Previous day's demand affects today's probability")
    if has_trend:
        print("✅ Temporal trend detected")
    
    if not (has_dow_effect or has_lag_effect or has_trend):
        print("✅ Fairly independent - simple Croston's is appropriate")
    else:
        print("\n🎯 **SUGGESTED MODEL:**")
        print("Use conditional probability based on:")
        if has_dow_effect:
            print("  - Day of week")
        if has_lag_effect:
            print("  - Previous day's demand")
        print("  - Average non-zero demand (conditional on having demand)")

finally:
    session.close()

print("\n" + "=" * 80)
