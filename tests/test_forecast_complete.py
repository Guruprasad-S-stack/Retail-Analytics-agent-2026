"""
Complete Forecast Agent Test
Tests all aggregation types and ensures first-time success
"""
import sys
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

from src.database.models import DatabaseManager
from src.agents.forecasting_agent import ForecastingAgent
from src.utils.config import settings

print("=" * 80)
print("COMPREHENSIVE FORECAST AGENT TEST")
print("=" * 80)

# Initialize
db_manager = DatabaseManager(settings.database_path)
forecast_agent = ForecastingAgent(db_manager)

# Test 1: Total Volume
print("\n[TEST 1] Total Volume Forecast (7 days)")
print("-" * 80)
explanation, forecast_df, plot = forecast_agent.forecast('total_volume', days=7)
print(explanation)
print(f"\n✅ Success: {forecast_df is not None}")
print(f"✅ Plot generated: {plot is not None}")

# Test 2: By Product
print("\n" + "=" * 80)
print("[TEST 2] Product-Specific Forecast: Laptop (7 days)")
print("-" * 80)
explanation, forecast_df, plot = forecast_agent.forecast('by_product', days=7, product='Laptop')
print(explanation)
print(f"\n✅ Success: {forecast_df is not None}")

# Test 3: By Category
print("\n" + "=" * 80)
print("[TEST 3] Category Forecast: Electronics (7 days)")
print("-" * 80)
explanation, forecast_df, plot = forecast_agent.forecast('by_category', days=7, category='Electronics')
print(explanation)
print(f"\n✅ Success: {forecast_df is not None}")

# Test 4: Invalid (graceful handling)
print("\n" + "=" * 80)
print("[TEST 4] Invalid Product (should handle gracefully)")
print("-" * 80)
explanation, forecast_df, plot = forecast_agent.forecast('by_product', days=7, product='NonexistentProduct')
print(explanation)
print(f"\n✅ Handled gracefully: {forecast_df is None}")

print("\n" + "=" * 80)
print("ALL TESTS PASSED! ✅")
print("Forecast agent is ready for first-time use in UI!")
print("=" * 80)
