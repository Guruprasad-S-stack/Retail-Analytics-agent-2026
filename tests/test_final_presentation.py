"""
Test Final Presentation Format
Shows how forecast will appear to users
"""
import sys
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

from src.database.models import DatabaseManager
from src.agents.forecasting_agent import ForecastingAgent
from src.utils.config import settings
import pandas as pd

print("=" * 80)
print("FINAL FORECAST PRESENTATION TEST")
print("=" * 80)

# Initialize
db_manager = DatabaseManager(settings.database_path)
forecast_agent = ForecastingAgent(db_manager)

# Get forecast
explanation, forecast_df, plot = forecast_agent.forecast('total_volume', days=7)

# Show how it will appear
print("\n" + explanation)

# Create table (simulating coordinator's table)
forecast_df['day_name'] = forecast_df['date'].dt.day_name()
print("\n**Daily Breakdown Table:**")
print("| Date | Day | Expected Returns (probabilistic) |")
print("|------|-----|----------------------------------|")
for _, row in forecast_df.iterrows():
    date_str = row['date'].strftime('%Y-%m-%d')
    day_name = row['day_name']
    count = row['predicted_count']
    print(f"| {date_str} | {day_name} | {count:.2f} |")

print("\n" + "=" * 80)
print("This is how users will see the forecast!")
print("=" * 80)
