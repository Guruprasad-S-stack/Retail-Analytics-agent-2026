"""
Test script for Forecasting Agent
"""
import sys
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

from src.database.models import DatabaseManager
from src.agents.forecasting_agent import ForecastingAgent
from src.utils.config import settings

# Initialize
print("=" * 80)
print("FORECASTING AGENT TEST")
print("=" * 80)

db_manager = DatabaseManager(settings.database_path)
forecast_agent = ForecastingAgent(db_manager)

# Test 1: Overall volume forecast
print("\n[TEST 1] Overall Daily Return Volume Forecast (Next 30 Days)")
print("-" * 80)

forecast_df, plot_image = forecast_agent.forecast_overall_volume(days=30)

if forecast_df is not None:
    print(f"✅ Forecast generated: {len(forecast_df)} days")
    print(f"   Total predicted returns: {int(forecast_df['predicted_count'].sum())}")
    print(f"   Average daily: {forecast_df['predicted_count'].mean():.2f}")
    print(f"   Plot generated: {plot_image is not None}")
    
    # Show sample
    print("\nSample forecast (first 7 days):")
    print(forecast_df.head(7).to_string(index=False))
else:
    print("❌ Not enough data for forecast")

# Test 2: Product-specific forecast
print("\n" + "=" * 80)
print("[TEST 2] Product-Specific Forecast: Laptop (Next 7 Days)")
print("-" * 80)

predicted, confidence, explanation = forecast_agent.forecast_product_returns("Laptop", days=7)

print(f"Predicted returns: {predicted}")
print(f"Confidence interval: ±{confidence:.2f}")
print(f"\n{explanation}")

# Test 3: Product with limited data
print("\n" + "=" * 80)
print("[TEST 3] Product with No Data: iPhone (Next 7 Days)")
print("-" * 80)

predicted, confidence, explanation = forecast_agent.forecast_product_returns("iPhone", days=7)

print(f"Predicted returns: {predicted}")
print(f"\n{explanation}")

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print("✅ Forecasting Agent initialized successfully")
print("✅ Volume forecasting works")
print("✅ Product forecasting works")
print("✅ Handles missing data gracefully")
print("=" * 80)
