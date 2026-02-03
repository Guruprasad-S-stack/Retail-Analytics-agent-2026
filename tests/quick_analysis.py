"""Quick intermittent demand analysis"""
import pandas as pd
import numpy as np
from sqlalchemy import create_engine

# Direct DB access
engine = create_engine('sqlite:///./data/returns.db')
query = "SELECT date, COUNT(*) as count FROM returns WHERE date <= '2025-03-31' GROUP BY date ORDER BY date"
daily = pd.read_sql(query, engine)
daily['date'] = pd.to_datetime(daily['date'])

# Fill missing dates
date_range = pd.date_range(daily['date'].min(), daily['date'].max(), freq='D')
daily = daily.set_index('date').reindex(date_range, fill_value=0).reset_index()
daily.columns = ['date', 'count']
daily['day_of_week'] = daily['date'].dt.dayofweek
daily['has_demand'] = (daily['count'] > 0).astype(int)

print("=" * 60)
print("INTERMITTENT DEMAND ANALYSIS")
print("=" * 60)

# Basic stats
print(f"\nTotal days: {len(daily)}")
print(f"Total returns: {daily['count'].sum()}")
print(f"Days with returns: {daily['has_demand'].sum()} ({daily['has_demand'].mean()*100:.1f}%)")
print(f"Days with zeros: {(1-daily['has_demand']).sum()} ({(1-daily['has_demand'].mean())*100:.1f}%)")

# Distribution
print(f"\nDemand distribution:")
for val in sorted(daily['count'].unique()):
    cnt = (daily['count'] == val).sum()
    print(f"  {val} returns: {cnt} days ({cnt/len(daily)*100:.1f}%)")

# Day of week
print(f"\nBy day of week:")
for dow in range(7):
    data_dow = daily[daily['day_of_week'] == dow]
    p_demand = data_dow['has_demand'].mean()
    avg = data_dow['count'].mean()
    day_name = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][dow]
    print(f"  {day_name}: P(demand)={p_demand:.2f}, Avg={avg:.2f}")

# Autocorrelation
daily['lag_demand'] = daily['has_demand'].shift(1)
p_demand_given_demand = daily[daily['lag_demand']==1]['has_demand'].mean()
p_demand_given_no_demand = daily[daily['lag_demand']==0]['has_demand'].mean()
p_unconditional = daily['has_demand'].mean()

print(f"\nAutocorrelation:")
print(f"  P(demand | had demand yesterday) = {p_demand_given_demand:.3f}")
print(f"  P(demand | NO demand yesterday)  = {p_demand_given_no_demand:.3f}")
print(f"  P(demand) unconditional          = {p_unconditional:.3f}")

if abs(p_demand_given_demand - p_unconditional) > 0.05:
    print("\n⚠️  DEPENDENCY: Yesterday affects today!")
else:
    print("\n✅ Fairly independent")

print("=" * 60)
