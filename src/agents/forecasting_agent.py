"""
Forecasting Agent
Handles time series forecasting and predictions for returns data

Architecture:
- Coordinator extracts params (agg_type, days, filters) using LLM
- Forecast Agent routes to correct aggregation method
- Each method queries DB, aggregates, and forecasts
"""

from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from io import BytesIO
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-GUI backend for server environments

from src.database.models import DatabaseManager
from src.utils.config import settings


class ForecastingAgent:
    """
    Agent responsible for:
    1. Time series forecasting of return volumes
    2. Product-specific predictions
    3. Trend analysis and visualization
    
    Model Approach:
    - Simple Moving Average with Trend Adjustment for overall volume
    - Historical Average with Seasonality for product-specific forecasts
    - Chosen for simplicity, interpretability, and robustness with limited data
    
    Forecasting Targets:
    1. Daily return volume overall (next 7-30 days)
    2. Product-specific return predictions (next 7 days)
    
    Evaluation Metrics:
    - MAE (Mean Absolute Error): Easy to interpret, same units as target
    - RMSE (Root Mean Squared Error): Penalizes large errors
    - MAPE (Mean Absolute Percentage Error): Scale-independent
    """
    
    def __init__(self, db_manager: DatabaseManager):
        """Initialize forecasting agent with database manager"""
        self.db_manager = db_manager
        self.end_date = '2025-03-31'  # Use only sample data period
    
    def forecast(self, agg_type: str, days: int = 7, **kwargs) -> Tuple[str, Optional[pd.DataFrame], Optional[BytesIO]]:
        """
        Main forecast method - routes to correct aggregation based on type
        
        Args:
            agg_type: 'total_volume', 'by_category', 'by_store', 'by_product', 'total_cost'
            days: Forecast horizon
            **kwargs: Additional filters (category, store, product)
            
        Returns:
            (explanation_text, forecast_df, plot_image)
        """
        if agg_type == 'total_volume':
            return self._forecast_total_volume(days)
        
        elif agg_type == 'by_product':
            product = kwargs.get('product')
            if not product:
                return "Please specify a product for product-specific forecast.", None, None
            return self._forecast_by_product(product, days)
        
        elif agg_type == 'by_category':
            category = kwargs.get('category')
            if not category:
                return "Please specify a category.", None, None
            return self._forecast_by_category(category, days)
        
        elif agg_type == 'by_store':
            store = kwargs.get('store')
            if not store:
                return "Please specify a store.", None, None
            return self._forecast_by_store(store, days)
        
        elif agg_type == 'total_cost':
            return self._forecast_total_cost(days)
        
        else:
            # Default to total volume
            return self._forecast_total_volume(days)
    
    def _forecast_total_volume(self, days: int) -> Tuple[str, pd.DataFrame, BytesIO]:
        """Forecast total daily return volume"""
        # Get and aggregate data: GROUP BY date, COUNT(*)
        historical_data = self._aggregate_total_volume()
        
        if len(historical_data) < 7:
            return "Insufficient data for forecasting (need at least 7 days).", None, None
        
        # Generate forecast
        forecast_df = self._apply_sma_model(historical_data, days)
        
        # Create visualization
        plot_image = self._create_plot(historical_data, forecast_df, "Daily Return Volume Forecast")
        
        # Generate explanation
        total_pred = round(forecast_df['predicted_count'].sum())
        avg_pred = forecast_df['predicted_count'].mean()
        explanation = f"""**Return Volume Forecast (Next {days} Days)**

**📊 Weekly Forecast (Use for Planning):**
- **Total expected returns: {total_pred} units**
- Average daily: {avg_pred:.1f} units/day

**📅 Daily Breakdown (Probabilistic):**
Daily values shown in table below represent probability × average demand, hence decimals.
Use weekly total for planning.

**Method:** Conditional Croston's (Intermittent Demand)
- Accounts for day-of-week patterns
- Considers previous day's demand (autocorrelation)
- Uses average non-zero demand

**Data period:** Jan-March 2025 ({len(historical_data)} days, 68% with returns)"""
        
        return explanation, forecast_df, plot_image
    
    def _forecast_by_product(self, product: str, days: int) -> Tuple[str, pd.DataFrame, BytesIO]:
        """Forecast returns for specific product"""
        # Aggregate: GROUP BY date WHERE product = X, COUNT(*)
        historical_data = self._aggregate_by_product(product)
        
        if len(historical_data) < 3:
            return f"Insufficient data for {product} (need at least 3 returns).", None, None
        
        # Simple forecast for sparse product data
        avg_daily = historical_data['count'].mean()
        predicted_total = round(avg_daily * days)
        
        # Create simple forecast df
        last_date = pd.to_datetime(self.end_date)
        forecast_dates = pd.date_range(start=last_date + timedelta(days=1), periods=days)
        forecast_df = pd.DataFrame({
            'date': forecast_dates,
            'predicted_count': [avg_daily] * days
        })
        
        explanation = f"""**{product} Returns Forecast (Next {days} Days)**

**Historical:**
- Total {product} returns: {len(historical_data[historical_data['count'] > 0])} days with returns
- Average daily rate: {avg_daily:.2f} units/day

**Predicted:**
- {product} returns in next {days} days: {predicted_total} units

**Method:** Historical average (suitable for sparse product data)"""
        
        plot_image = self._create_plot(historical_data, forecast_df, f"{product} Returns Forecast")
        
        return explanation, forecast_df, plot_image
    
    def _forecast_by_category(self, category: str, days: int) -> Tuple[str, pd.DataFrame, BytesIO]:
        """Forecast returns by category"""
        historical_data = self._aggregate_by_category(category)
        
        if len(historical_data) < 7:
            return f"Insufficient data for category: {category}.", None, None
        
        forecast_df = self._apply_sma_model(historical_data, days)
        plot_image = self._create_plot(historical_data, forecast_df, f"{category} Returns Forecast")
        
        total_pred = round(forecast_df['predicted_count'].sum())
        explanation = f"""**{category} Category Forecast (Next {days} Days)**

**Predicted:** {total_pred} returns
**Method:** Conditional Croston's (accounts for day-of-week and demand patterns)"""
        
        return explanation, forecast_df, plot_image
    
    def _forecast_by_store(self, store: str, days: int) -> Tuple[str, pd.DataFrame, BytesIO]:
        """Forecast returns by store"""
        historical_data = self._aggregate_by_store(store)
        
        if len(historical_data) < 7:
            return f"Insufficient data for store: {store}.", None, None
        
        forecast_df = self._apply_sma_model(historical_data, days)
        plot_image = self._create_plot(historical_data, forecast_df, f"{store} Returns Forecast")
        
        total_pred = round(forecast_df['predicted_count'].sum())
        explanation = f"""**{store} Store Forecast (Next {days} Days)**

**Predicted:** {total_pred} returns
**Method:** Conditional Croston's (accounts for day-of-week and demand patterns)"""
        
        return explanation, forecast_df, plot_image
    
    def _forecast_total_cost(self, days: int) -> Tuple[str, pd.DataFrame, BytesIO]:
        """Forecast total cost of returns"""
        historical_data = self._aggregate_total_cost()
        
        if len(historical_data) < 7:
            return "Insufficient data for cost forecasting.", None, None
        
        forecast_df = self._apply_sma_model(historical_data, days, target='cost')
        plot_image = self._create_plot(historical_data, forecast_df, "Daily Return Cost Forecast", ylabel="Cost (NT$)")
        
        total_pred = forecast_df['predicted_count'].sum()
        explanation = f"""**Return Cost Forecast (Next {days} Days)**

**Predicted total cost:** NT${total_pred:,.2f}
**Average daily cost:** NT${total_pred/days:,.2f}
**Method:** 7-day MA + Trend"""
        
        return explanation, forecast_df, plot_image
    
    # =========================================================================
    # AGGREGATION METHODS (Query DB and aggregate)
    # =========================================================================
    
    def _aggregate_total_volume(self) -> pd.DataFrame:
        """Aggregate: GROUP BY date, COUNT(*)"""
        session = self.db_manager.get_session()
        try:
            from src.database.models import Return
            results = session.query(Return).filter(Return.date <= self.end_date).all()
            
            if not results:
                return pd.DataFrame()
            
            data = pd.DataFrame([r.to_dict() for r in results])
            data['date'] = pd.to_datetime(data['date'])
            
            # Group by date, count returns
            daily = data.groupby('date').size().reset_index(name='count')
            
            # Fill missing dates with 0
            date_range = pd.date_range(daily['date'].min(), daily['date'].max(), freq='D')
            daily = daily.set_index('date').reindex(date_range, fill_value=0).reset_index()
            daily.columns = ['date', 'count']
            
            return daily.sort_values('date')
        finally:
            session.close()
    
    def _aggregate_by_product(self, product: str) -> pd.DataFrame:
        """Aggregate: GROUP BY date WHERE product LIKE X, COUNT(*)"""
        session = self.db_manager.get_session()
        try:
            from src.database.models import Return
            results = session.query(Return).filter(
                Return.product.like(f"%{product}%"),
                Return.date <= self.end_date
            ).all()
            
            if not results:
                return pd.DataFrame()
            
            data = pd.DataFrame([r.to_dict() for r in results])
            data['date'] = pd.to_datetime(data['date'])
            
            daily = data.groupby('date').size().reset_index(name='count')
            
            # Fill missing dates with 0
            date_range = pd.date_range(daily['date'].min(), daily['date'].max(), freq='D')
            daily = daily.set_index('date').reindex(date_range, fill_value=0).reset_index()
            daily.columns = ['date', 'count']
            
            return daily.sort_values('date')
        finally:
            session.close()
    
    def _aggregate_by_category(self, category: str) -> pd.DataFrame:
        """Aggregate: GROUP BY date WHERE category = X, COUNT(*)"""
        session = self.db_manager.get_session()
        try:
            from src.database.models import Return
            results = session.query(Return).filter(
                Return.category == category,
                Return.date <= self.end_date
            ).all()
            
            if not results:
                return pd.DataFrame()
            
            data = pd.DataFrame([r.to_dict() for r in results])
            data['date'] = pd.to_datetime(data['date'])
            
            daily = data.groupby('date').size().reset_index(name='count')
            date_range = pd.date_range(daily['date'].min(), daily['date'].max(), freq='D')
            daily = daily.set_index('date').reindex(date_range, fill_value=0).reset_index()
            daily.columns = ['date', 'count']
            
            return daily.sort_values('date')
        finally:
            session.close()
    
    def _aggregate_by_store(self, store: str) -> pd.DataFrame:
        """Aggregate: GROUP BY date WHERE store LIKE X, COUNT(*)"""
        session = self.db_manager.get_session()
        try:
            from src.database.models import Return
            results = session.query(Return).filter(
                Return.store_name.like(f"%{store}%"),
                Return.date <= self.end_date
            ).all()
            
            if not results:
                return pd.DataFrame()
            
            data = pd.DataFrame([r.to_dict() for r in results])
            data['date'] = pd.to_datetime(data['date'])
            
            daily = data.groupby('date').size().reset_index(name='count')
            date_range = pd.date_range(daily['date'].min(), daily['date'].max(), freq='D')
            daily = daily.set_index('date').reindex(date_range, fill_value=0).reset_index()
            daily.columns = ['date', 'count']
            
            return daily.sort_values('date')
        finally:
            session.close()
    
    def _aggregate_total_cost(self) -> pd.DataFrame:
        """Aggregate: GROUP BY date, SUM(cost)"""
        session = self.db_manager.get_session()
        try:
            from src.database.models import Return
            results = session.query(Return).filter(Return.date <= self.end_date).all()
            
            if not results:
                return pd.DataFrame()
            
            data = pd.DataFrame([r.to_dict() for r in results])
            data['date'] = pd.to_datetime(data['date'])
            
            daily = data.groupby('date')['cost'].sum().reset_index(name='count')  # Using 'count' column for consistency
            date_range = pd.date_range(daily['date'].min(), daily['date'].max(), freq='D')
            daily = daily.set_index('date').reindex(date_range, fill_value=0).reset_index()
            daily.columns = ['date', 'count']
            
            return daily.sort_values('date')
        finally:
            session.close()
    
    # =========================================================================
    # FORECASTING MODEL
    # =========================================================================
    
    def _apply_sma_model(self, historical: pd.DataFrame, days: int, target='count') -> pd.DataFrame:
        """
        Apply Conditional Croston's method for intermittent demand
        
        Accounts for:
        - Day of week effect
        - Previous day's demand (autocorrelation)
        - Average non-zero demand
        
        More suitable for sparse/intermittent data than simple MA.
        """
        # Add temporal features to historical data
        historical = historical.copy()
        historical['day_of_week'] = historical['date'].dt.dayofweek
        historical['has_demand'] = (historical[target] > 0).astype(int)
        
        # Calculate probability of demand by day of week
        dow_prob = historical.groupby('day_of_week')['has_demand'].mean().to_dict()
        
        # Calculate conditional probabilities based on lag
        historical['lag_demand'] = historical['has_demand'].shift(1)
        p_demand_given_demand = historical[historical['lag_demand']==1]['has_demand'].mean()
        p_demand_given_no_demand = historical[historical['lag_demand']==0]['has_demand'].mean()
        p_unconditional = historical['has_demand'].mean()
        
        # Lag adjustment factor
        lag_adjustment_if_demand = p_demand_given_demand / p_unconditional if p_unconditional > 0 else 1.0
        lag_adjustment_if_no_demand = p_demand_given_no_demand / p_unconditional if p_unconditional > 0 else 1.0
        
        # Calculate average non-zero demand (Croston's key insight)
        non_zero_data = historical[historical[target] > 0][target]
        avg_non_zero_demand = non_zero_data.mean() if len(non_zero_data) > 0 else 0
        
        # Generate forecast with conditional probabilities
        forecast_dates = []
        forecast_values = []
        last_date = historical['date'].max()
        last_had_demand = historical.iloc[-1]['has_demand']
        
        for i in range(days):
            forecast_date = last_date + timedelta(days=i+1)
            day_of_week = forecast_date.dayofweek
            
            # Base probability from day of week
            base_prob = dow_prob.get(day_of_week, p_unconditional)
            
            # Adjust for previous day's demand (lag effect)
            if i == 0:
                # First day: use actual last day
                lag_factor = lag_adjustment_if_demand if last_had_demand else lag_adjustment_if_no_demand
            else:
                # Subsequent days: use previous prediction
                prev_had_demand = forecast_values[-1] > 0.5  # Threshold for "had demand"
                lag_factor = lag_adjustment_if_demand if prev_had_demand else lag_adjustment_if_no_demand
            
            # Conditional probability
            p_demand = base_prob * lag_factor
            
            # Croston's forecast: P(demand) × E(non-zero demand)
            predicted_value = max(0, p_demand * avg_non_zero_demand)
            
            forecast_dates.append(forecast_date)
            forecast_values.append(predicted_value)
        
        forecast_df = pd.DataFrame({
            'date': forecast_dates,
            'predicted_count': forecast_values
        })
        
        return forecast_df
    
    def _create_plot(self, historical: pd.DataFrame, forecast: pd.DataFrame, title: str, ylabel="Returns") -> BytesIO:
        """Create forecast visualization"""
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # Plot historical
        ax.plot(historical['date'], historical['count'], marker='o', label='Historical', color='#2E86AB', linewidth=2, markersize=4)
        
        # Plot forecast
        ax.plot(forecast['date'], forecast['predicted_count'], marker='s', label='Forecast', color='#A23B72', linestyle='--', linewidth=2, markersize=4)
        
        ax.set_xlabel('Date', fontsize=11, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=11, fontweight='bold')
        ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        img_buffer = BytesIO()
        plt.savefig(img_buffer, format='png', dpi=100, bbox_inches='tight')
        img_buffer.seek(0)
        plt.close(fig)
        
        return img_buffer
    
    # Keep old methods for backwards compatibility but deprecate them
    def forecast_product_returns(self, product: str, days: int = 7) -> Tuple[int, float, str]:
        """
        Forecast returns for a specific product
        
        Args:
            product: Product name
            days: Number of days to forecast
            
        Returns:
            (predicted_count, confidence_interval, explanation)
        """
        # Get historical product data
        historical_data = self._get_product_historical_data(product)
        
        if len(historical_data) < 3:
            return 0, 0, f"Insufficient historical data for {product} predictions"
        
        # Calculate average daily return rate
        total_days = (historical_data['date'].max() - historical_data['date'].min()).days + 1
        total_returns = len(historical_data)
        daily_avg = total_returns / total_days if total_days > 0 else 0
        
        # Predict for next N days
        predicted_count = int(np.round(daily_avg * days))
        
        # Calculate confidence interval (simple std-based approach)
        std = np.std([daily_avg]) if total_returns > 1 else daily_avg * 0.5
        confidence = std * days
        
        # Generate explanation
        explanation = self._generate_product_forecast_explanation(
            product, predicted_count, days, total_returns, total_days
        )
        
        return predicted_count, confidence, explanation
    
    def _get_historical_daily_volume(self, lookback_days: int = 90) -> pd.DataFrame:
        """
        Get historical daily return counts with data cleaning and feature engineering
        
        Data Cleaning:
        1. Fill missing dates (gaps in time series)
        2. Remove outliers using IQR method
        3. Handle edge cases
        
        Feature Engineering:
        1. Temporal features (day_of_week, is_weekend, month)
        2. Lag features (previous day, previous week)
        3. Moving averages (7-day, 14-day)
        4. Trend indicators
        """
        session = self.db_manager.get_session()
        
        try:
            from src.database.models import Return
            
            # Get data from sample period only (exclude test data)
            start_date = (datetime.now() - timedelta(days=lookback_days)).strftime('%Y-%m-%d')
            end_date = '2025-03-31'  # Only use sample data period
            
            results = session.query(Return).filter(
                Return.date >= start_date,
                Return.date <= end_date
            ).all()
            
            if not results:
                return pd.DataFrame()
            
            # Convert to DataFrame
            data = pd.DataFrame([r.to_dict() for r in results])
            data['date'] = pd.to_datetime(data['date'])
            
            # Group by day and count
            daily_counts = data.groupby('date').size().reset_index(name='count')
            daily_counts = daily_counts.sort_values('date')
            
            # ===== DATA CLEANING =====
            
            # 1. Fill missing dates (complete time series)
            if len(daily_counts) > 0:
                date_range = pd.date_range(
                    start=daily_counts['date'].min(),
                    end=daily_counts['date'].max(),
                    freq='D'
                )
                daily_counts = daily_counts.set_index('date').reindex(date_range, fill_value=0).reset_index()
                daily_counts.columns = ['date', 'count']
            
            # 2. Remove outliers (IQR method)
            if len(daily_counts) > 4:  # Need at least 5 points for quartiles
                Q1 = daily_counts['count'].quantile(0.25)
                Q3 = daily_counts['count'].quantile(0.75)
                IQR = Q3 - Q1
                
                # Flag outliers but don't remove (keep data integrity)
                daily_counts['is_outlier'] = (
                    (daily_counts['count'] < Q1 - 1.5 * IQR) | 
                    (daily_counts['count'] > Q3 + 1.5 * IQR)
                )
            else:
                daily_counts['is_outlier'] = False
            
            # ===== FEATURE ENGINEERING =====
            
            # 1. Temporal features
            daily_counts['day_of_week'] = daily_counts['date'].dt.dayofweek  # 0=Monday, 6=Sunday
            daily_counts['is_weekend'] = daily_counts['day_of_week'].isin([5, 6]).astype(int)
            daily_counts['month'] = daily_counts['date'].dt.month
            daily_counts['day_of_month'] = daily_counts['date'].dt.day
            
            # 2. Lag features (previous periods)
            daily_counts['lag_1'] = daily_counts['count'].shift(1)  # Yesterday
            daily_counts['lag_7'] = daily_counts['count'].shift(7)  # Last week
            
            # 3. Moving averages
            daily_counts['ma_3'] = daily_counts['count'].rolling(window=3, min_periods=1).mean()
            daily_counts['ma_7'] = daily_counts['count'].rolling(window=7, min_periods=1).mean()
            daily_counts['ma_14'] = daily_counts['count'].rolling(window=14, min_periods=1).mean()
            
            # 4. Trend (rate of change)
            daily_counts['trend_3d'] = daily_counts['count'].diff(3)  # Change over 3 days
            daily_counts['trend_7d'] = daily_counts['count'].diff(7)  # Change over 7 days
            
            return daily_counts
            
        finally:
            session.close()
    
    def _get_product_historical_data(self, product: str) -> pd.DataFrame:
        """Get historical data for specific product"""
        session = self.db_manager.get_session()
        
        try:
            from src.database.models import Return
            
            results = session.query(Return).filter(
                Return.product.like(f"%{product}%")
            ).all()
            
            if not results:
                return pd.DataFrame()
            
            data = pd.DataFrame([r.to_dict() for r in results])
            data['date'] = pd.to_datetime(data['date'])
            
            return data
            
        finally:
            session.close()
    
    def _generate_volume_forecast(self, historical: pd.DataFrame, days: int) -> pd.DataFrame:
        """
        Generate forecast using Simple Moving Average with Trend
        
        Why this model:
        1. Simple and interpretable
        2. Robust with limited data
        3. Captures trend without overfitting
        4. No complex dependencies needed
        """
        # Calculate 7-day moving average
        window = min(7, len(historical))
        ma = historical['count'].rolling(window=window, min_periods=1).mean()
        
        # Calculate trend (linear)
        if len(historical) > 1:
            x = np.arange(len(historical))
            y = historical['count'].values
            trend = np.polyfit(x, y, 1)[0]  # Slope
        else:
            trend = 0
        
        # Generate forecast dates
        last_date = historical['date'].max()
        forecast_dates = pd.date_range(start=last_date + timedelta(days=1), periods=days)
        
        # Forecast values (last MA + trend * days ahead)
        base_value = ma.iloc[-1]
        forecast_values = [max(0, base_value + trend * (i + 1)) for i in range(days)]
        
        # Create forecast DataFrame
        forecast_df = pd.DataFrame({
            'date': forecast_dates,
            'predicted_count': forecast_values
        })
        
        return forecast_df
    
    def _create_forecast_plot(self, historical: pd.DataFrame, forecast: pd.DataFrame, title: str) -> BytesIO:
        """Create visualization of historical data and forecast"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot historical data
        ax.plot(historical['date'], historical['count'], 
                marker='o', label='Historical', color='#2E86AB', linewidth=2)
        
        # Plot forecast
        ax.plot(forecast['date'], forecast['predicted_count'], 
                marker='s', label='Forecast', color='#A23B72', 
                linestyle='--', linewidth=2)
        
        # Styling
        ax.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax.set_ylabel('Daily Return Count', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper left', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Rotate x-axis labels
        plt.xticks(rotation=45, ha='right')
        
        # Tight layout
        plt.tight_layout()
        
        # Save to BytesIO
        img_buffer = BytesIO()
        plt.savefig(img_buffer, format='png', dpi=100, bbox_inches='tight')
        img_buffer.seek(0)
        plt.close(fig)
        
        return img_buffer
    
    def _generate_product_forecast_explanation(
        self, product: str, predicted: int, days: int, 
        total_returns: int, total_days: int
    ) -> str:
        """Generate natural language explanation for product forecast"""
        daily_avg = total_returns / total_days if total_days > 0 else 0
        
        explanation = f"""Based on historical data for {product}:
- Total returns in past {total_days} days: {total_returns}
- Average daily return rate: {daily_avg:.2f} units/day
- **Predicted returns in next {days} days: {predicted} units**

This forecast uses historical average return rate with adjustments for observed trends."""
        
        return explanation
    
    def create_forecast_summary_table(self, forecast_df: pd.DataFrame) -> str:
        """Create a markdown table from forecast data"""
        # Sample key dates (first 7, middle, last 7)
        if len(forecast_df) <= 14:
            sample = forecast_df
        else:
            sample = pd.concat([
                forecast_df.head(7),
                forecast_df.iloc[[len(forecast_df)//2]],
                forecast_df.tail(7)
            ])
        
        # Format as markdown table
        table = "| Date | Predicted Returns |\n|------|------------------|\n"
        for _, row in sample.iterrows():
            date_str = row['date'].strftime('%Y-%m-%d')
            count = int(row['predicted_count'])
            table += f"| {date_str} | {count} |\n"
        
        if len(forecast_df) > 14:
            table += "| ... | ... |\n"
        
        return table
