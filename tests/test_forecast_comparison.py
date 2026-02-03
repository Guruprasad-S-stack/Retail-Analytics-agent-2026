"""
Compare Old vs New Forecast Approach
Shows why rolling forecast makes more sense
"""
import numpy as np
import pandas as pd

print("=" * 80)
print("FORECAST APPROACH COMPARISON")
print("=" * 80)

# Example historical data (last 7 days)
historical = [1, 0, 2, 1, 3, 0, 2]
print(f"\nHistorical data (last 7 days): {historical}")

# Calculate base MA and trend
ma_base = np.mean(historical)
trend = 0.1  # Upward trend

print(f"\nBase 7-day MA: {ma_base:.2f}")
print(f"Trend: {trend:.2f}")

print("\n" + "=" * 80)
print("OLD APPROACH (Static Extrapolation)")
print("=" * 80)
print("\nProblem: Uses same base value for all predictions\n")

old_forecasts = []
for i in range(1, 8):
    pred = ma_base + trend * i
    old_forecasts.append(pred)
    print(f"Day {i}: {ma_base:.2f} + {trend:.2f}*{i} = {pred:.2f}")

old_total = sum(old_forecasts)
print(f"\n📊 Total (7 days): {old_total:.2f} → {round(old_total)} units")

print("\n" + "=" * 80)
print("NEW APPROACH (Rolling/Recursive Forecast)")
print("=" * 80)
print("\nBetter: Each prediction uses previous predictions\n")

new_forecasts = []
window = historical.copy()

for i in range(1, 8):
    # Calculate MA from rolling window
    current_ma = np.mean(window[-7:])
    pred = current_ma + trend
    new_forecasts.append(pred)
    
    # Show calculation
    window_str = ', '.join([f"{x:.2f}" for x in window[-7:]])
    print(f"Day {i}: MA([{window_str}]) + {trend:.2f} = {current_ma:.2f} + {trend:.2f} = {pred:.2f}")
    
    # Add prediction to window for next iteration
    window.append(pred)

new_total = sum(new_forecasts)
print(f"\n📊 Total (7 days): {new_total:.2f} → {round(new_total)} units")

print("\n" + "=" * 80)
print("COMPARISON")
print("=" * 80)
print(f"Old approach total: {round(old_total)} units")
print(f"New approach total: {round(new_total)} units")
print(f"Difference: {abs(round(old_total) - round(new_total))} units")
print("\n✅ New approach is more realistic - predictions adapt as we move forward!")
print("=" * 80)
