import streamlit as st

# Page configuration
st.set_page_config(
    page_title="AI Market Trend Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
import sys
import os


# Add the current directory to Python path to fix import issues
sys.path.append(os.path.dirname(__file__))

try:
    from utils.data_loader import DataLoader
    from utils.models import PredictiveModels
    from utils.visualization import MarketVisualizations
    st.success("✅ All imports successful!")
except ImportError as e:
    st.error(f"❌ Import error: {e}")
    st.info("Please check that all files are in the correct location")
    st.stop()

import warnings
warnings.filterwarnings('ignore')


# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .prediction-positive {
        color: #2ca02c;
        font-weight: bold;
    }
    .prediction-negative {
        color: #d62728;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

class MarketTrendApp:
    def __init__(self):
        self.data_loader = DataLoader()
        self.models = PredictiveModels()
        self.viz = MarketVisualizations()
        self.data = None
        
    def run(self):
        # Header
        st.markdown('<h1 class="main-header">🤖 AI Market Trend Analyzer</h1>', unsafe_allow_html=True)
        
        # Sidebar
        self.render_sidebar()
        
        # Main content
        if self.data is not None:
            self.render_main_content()
        else:
            self.render_welcome()
    
    def render_sidebar(self):
        """Render sidebar controls"""
        st.sidebar.title("🔧 Configuration")
        
        # Data source selection
        data_type = st.sidebar.selectbox(
            "Select Data Source",
            ["stock", "crypto", "sample"],
            format_func=lambda x: x.title()
        )
        
        # Symbol selection based on data type
        if data_type == "stock":
            symbol = st.sidebar.selectbox("Select Stock", self.data_loader.available_datasets['stock'])
        elif data_type == "crypto":
            symbol = st.sidebar.selectbox("Select Cryptocurrency", self.data_loader.available_datasets['crypto'])
        else:
            symbol = "Sample Stock Data"
        
        # Period selection
        period = st.sidebar.selectbox(
            "Data Period",
            ["1y", "2y", "5y", "max"],
            index=1
        )
        
        # Model selection
        selected_models = st.sidebar.multiselect(
            "Select AI Models",
            ["Random Forest", "Linear Regression", "Simple Forecast"],
            default=["Random Forest", "Linear Regression"]
        )
        
        # Forecast period
        forecast_days = st.sidebar.slider(
            "Forecast Period (Days)",
            min_value=7,
            max_value=90,
            value=30
        )
        
        # Store selected models in session state
        st.session_state.selected_models = selected_models
        
        # Load data button
        if st.sidebar.button("🚀 Load & Analyze Data", type="primary"):
            with st.spinner("Loading market data..."):
                self.data = self.data_loader.load_data(data_type, symbol, period)
                if self.data is not None:
                    self.data = self.data_loader.preprocess_data(self.data)
                    st.sidebar.success("Data loaded successfully!")
                else:
                    st.sidebar.error("Failed to load data. Please try again.")
        
        # Additional information
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 📊 About")
        st.sidebar.info(
            "This AI system analyzes market trends using multiple machine learning models."
        )
    
    def render_welcome(self):
        """Render welcome page"""
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            st.markdown("""
            <div style='text-align: center;'>
                <h2>Welcome to AI Market Trend Analyzer</h2>
                <p>Get started by configuring your analysis in the sidebar and loading market data.</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            ### 🎯 Features:
            - **Real-time Data**: Fetch live market data from various sources
            - **Multiple AI Models**: Compare different predictive algorithms
            - **Interactive Visualizations**: Explore trends and forecasts
            - **Automated Insights**: Get AI-generated market insights
            - **Risk Analysis**: Understand market volatility and patterns
            
            ### 📈 Supported Data Sources:
            - **Stocks**: Apple, Google, Microsoft, Tesla, Amazon
            - **Cryptocurrencies**: Bitcoin, Ethereum, Cardano
            - **Sample Data**: Synthetic data for testing
            """)
    
    def render_main_content(self):
        """Render main application content"""
        # Key metrics
        self.render_key_metrics()
        
        # Tabbed interface
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊 Market Overview", 
            "🤖 AI Predictions", 
            "📈 Forecasts", 
            "🔍 Insights",
            "📋 Data Details"
        ])
        
        with tab1:
            self.render_market_overview()
        
        with tab2:
            self.render_ai_predictions()
        
        with tab3:
            self.render_forecasts(forecast_days=30)
        
        with tab4:
            self.render_insights()
        
        with tab5:
            self.render_data_details()
    
    def render_key_metrics(self):
        """Render key market metrics"""
        if self.data is None:
            return
        
        latest = self.data.iloc[-1]
        prev_close = self.data.iloc[-2]['Close'] if len(self.data) > 1 else latest['Close']
        
        price_change = latest['Close'] - prev_close
        price_change_pct = (price_change / prev_close) * 100
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric(
                "Current Price",
                f"${latest['Close']:.2f}",
                f"{price_change:.2f} ({price_change_pct:.2f}%)",
                delta_color="normal" if price_change >= 0 else "inverse"
            )
        
        with col2:
            st.metric("Daily High", f"${latest['High']:.2f}")
        
        with col3:
            st.metric("Daily Low", f"${latest['Low']:.2f}")
        
        with col4:
            st.metric("Volume", f"{latest['Volume']:,.0f}")
        
        with col5:
            volatility = latest['Volatility'] * 100 if 'Volatility' in latest else 0
            st.metric("Volatility", f"{volatility:.2f}%")
    
    def render_market_overview(self):
        """Render market overview charts"""
        st.header("Market Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Price chart
            fig = self.viz.create_price_chart(self.data, "Price History with Moving Averages")
            st.plotly_chart(fig, use_container_width=True)
            
            # Returns distribution
            fig = self.viz.create_returns_distribution(self.data)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Volume chart
            fig = self.viz.create_volume_chart(self.data)
            st.plotly_chart(fig, use_container_width=True)
            
            # Correlation heatmap
            fig = self.viz.create_correlation_heatmap(self.data)
            st.plotly_chart(fig, use_container_width=True)
    
    def render_ai_predictions(self):
        """Render AI model predictions and comparisons"""
        st.header("AI Model Predictions")
        
        if st.button("🚀 Train AI Models", type="primary"):
            with st.spinner("Training AI models... This may take a few minutes."):
                # Train Random Forest
                if "Random Forest" in st.session_state.get('selected_models', []):
                    with st.expander("Random Forest Results", expanded=True):
                        y_test, y_pred = self.models.train_random_forest(self.data)
                        if y_test is not None and y_pred is not None:
                            metrics = self.models.models['random_forest']['metrics']
                            
                            col1, col2, col3 = st.columns(3)
                            col1.metric("MAE", f"${metrics['MAE']:.2f}")
                            col2.metric("RMSE", f"${metrics['RMSE']:.2f}")
                            col3.metric("R² Score", f"{metrics['R2']:.3f}")
                            
                            # Plot actual vs predicted
                            fig = go.Figure()
                            fig.add_trace(go.Scatter(
                                x=list(range(len(y_test))),
                                y=y_test,
                                mode='lines',
                                name='Actual',
                                line=dict(color='blue')
                            ))
                            fig.add_trace(go.Scatter(
                                x=list(range(len(y_pred))),
                                y=y_pred,
                                mode='lines',
                                name='Predicted',
                                line=dict(color='red', dash='dash')
                            ))
                            fig.update_layout(title="Random Forest: Actual vs Predicted")
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.error("Failed to train Random Forest model")
                
                # Train Linear Regression
                if "Linear Regression" in st.session_state.get('selected_models', []):
                    with st.expander("Linear Regression Results", expanded=True):
                        y_test, y_pred = self.models.train_linear_regression(self.data)
                        if y_test is not None and y_pred is not None:
                            metrics = self.models.models['linear_regression']['metrics']
                            
                            col1, col2, col3 = st.columns(3)
                            col1.metric("MAE", f"${metrics['MAE']:.2f}")
                            col2.metric("RMSE", f"${metrics['RMSE']:.2f}")
                            col3.metric("R² Score", f"{metrics['R2']:.3f}")
                            
                            # Plot actual vs predicted
                            fig = go.Figure()
                            fig.add_trace(go.Scatter(
                                x=list(range(len(y_test))),
                                y=y_test,
                                mode='lines',
                                name='Actual',
                                line=dict(color='blue')
                            ))
                            fig.add_trace(go.Scatter(
                                x=list(range(len(y_pred))),
                                y=y_pred,
                                mode='lines',
                                name='Predicted',
                                line=dict(color='green', dash='dash')
                            ))
                            fig.update_layout(title="Linear Regression: Actual vs Predicted")
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.error("Failed to train Linear Regression model")
        
        # Model comparison
        if len(self.models.models) > 1:
            st.subheader("Model Performance Comparison")
            metrics_dict = {}
            for model_name, model_data in self.models.models.items():
                if 'metrics' in model_data:
                    metrics_dict[model_name] = model_data['metrics']
            
            if metrics_dict:
                fig = self.viz.create_model_comparison(metrics_dict)
                st.plotly_chart(fig, use_container_width=True)
    
    def render_forecasts(self, forecast_days=30):
        """Render future forecasts"""
        st.header("Future Price Forecasts")
        
        # Add simple forecast option even if no models trained
        model_options = ["simple_forecast"]
        if self.models.models:
            model_options.extend(list(self.models.models.keys()))
        
        col1, col2 = st.columns(2)
        
        with col1:
            model_choice = st.selectbox(
                "Select Model for Forecast",
                model_options
            )
        
        with col2:
            confidence = st.slider(
                "Confidence Level",
                min_value=0.7,
                max_value=0.95,
                value=0.8,
                step=0.05
            )
        
        if st.button("Generate Forecast", type="primary"):
            with st.spinner("Generating forecast..."):
                if model_choice == "simple_forecast":
                    forecast = self.models.simple_forecast(self.data, forecast_days)
                else:
                    forecast = self.models.predict_future(model_choice, self.data, forecast_days)
                
                if forecast is not None:
                    # Create forecast visualization
                    last_date = self.data['Date'].iloc[-1]
                    future_dates = pd.date_range(
                        start=last_date + pd.Timedelta(days=1),
                        periods=forecast_days,
                        freq='D'
                    )
                    
                    fig = go.Figure()
                    
                    # Historical data
                    fig.add_trace(go.Scatter(
                        x=self.data['Date'],
                        y=self.data['Close'],
                        mode='lines',
                        name='Historical',
                        line=dict(color='blue', width=2)
                    ))
                    
                    # Forecast
                    fig.add_trace(go.Scatter(
                        x=future_dates,
                        y=forecast,
                        mode='lines',
                        name='Forecast',
                        line=dict(color='red', width=2, dash='dash')
                    ))
                    
                    fig.update_layout(
                        title=f'{model_choice} Forecast',
                        xaxis_title='Date',
                        yaxis_title='Price',
                        template='plotly_white',
                        height=500
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Forecast summary
                    last_price = self.data['Close'].iloc[-1]
                    forecast_price = forecast[-1]
                    change = forecast_price - last_price
                    change_pct = (change / last_price) * 100
                    
                    st.subheader("📋 Forecast Summary")
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Current Price", f"${last_price:.2f}")
                    col2.metric(
                        f"Forecast Price ({forecast_days} days)",
                        f"${forecast_price:.2f}",
                        f"{change:.2f} ({change_pct:.2f}%)",
                        delta_color="normal" if change >= 0 else "inverse"
                    )
                    col3.metric(
                        "Confidence",
                        f"{(confidence * 100):.0f}%"
                    )
                else:
                    st.error("Failed to generate forecast")
    
    def render_insights(self):
        """Render AI-generated insights"""
        st.header("🤖 AI-Generated Insights")
        
        if self.data is None:
            return
        
        # Calculate insights
        latest = self.data.iloc[-1]
        week_ago = self.data.iloc[-7] if len(self.data) > 7 else self.data.iloc[0]
        month_ago = self.data.iloc[-30] if len(self.data) > 30 else self.data.iloc[0]
        
        # Price changes
        weekly_change = ((latest['Close'] - week_ago['Close']) / week_ago['Close']) * 100
        monthly_change = ((latest['Close'] - month_ago['Close']) / month_ago['Close']) * 100
        
        # Volatility analysis
        recent_volatility = self.data['Daily_Return'].tail(30).std() * 100
        historical_volatility = self.data['Daily_Return'].std() * 100
        
        # Trend analysis
        short_trend = "Bullish" if latest['MA_7'] > latest['MA_30'] else "Bearish"
        long_trend = "Bullish" if latest['Close'] > month_ago['Close'] else "Bearish"
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📈 Market Analysis")
            
            # Trend indicators
            st.metric("Weekly Performance", f"{weekly_change:.2f}%")
            st.metric("Monthly Performance", f"{monthly_change:.2f}%")
            st.metric("Short-term Trend", short_trend)
            st.metric("Long-term Trend", long_trend)
            
            # Volatility alert
            if recent_volatility > historical_volatility * 1.5:
                st.warning("⚠️ High volatility detected in recent trading")
            else:
                st.success("✅ Volatility within normal range")
        
        with col2:
            st.subheader("💡 Trading Insights")
            
            insights = []
            
            # Generate insights based on data
            if weekly_change > 5:
                insights.append("📈 Strong upward momentum in recent week")
            elif weekly_change < -5:
                insights.append("📉 Significant downward pressure this week")
            
            if monthly_change > 15:
                insights.append("🚀 Excellent monthly performance")
            elif monthly_change < -15:
                insights.append("🔻 Challenging monthly performance")
            
            if short_trend == "Bullish" and long_trend == "Bullish":
                insights.append("✅ Strong bullish trend across timeframes")
            elif short_trend == "Bearish" and long_trend == "Bearish":
                insights.append("❌ Strong bearish trend across timeframes")
            elif short_trend == "Bullish" and long_trend == "Bearish":
                insights.append("🔄 Potential trend reversal forming")
            
            if recent_volatility > historical_volatility:
                insights.append("⚡ Increased market volatility")
            else:
                insights.append("🔄 Stable market conditions")
            
            # Display insights
            if insights:
                st.subheader("Key Insights")
                for insight in insights:
                    st.info(insight)
            else:
                st.info("No significant insights detected in current market data.")
    
    def render_data_details(self):
        """Render data details and statistics"""
        st.header("Data Details")
        
        if self.data is None:
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Data Summary")
            st.dataframe(self.data.describe(), use_container_width=True)
        
        with col2:
            st.subheader("Recent Data")
            st.dataframe(self.data.tail(10), use_container_width=True)
        
        # Additional statistics
        st.subheader("Statistical Analysis")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            total_return = ((self.data['Close'].iloc[-1] - self.data['Close'].iloc[0]) / self.data['Close'].iloc[0]) * 100
            st.metric("Total Return", f"{total_return:.2f}%")
        
        with col2:
            avg_daily_return = self.data['Daily_Return'].mean() * 100
            st.metric("Avg Daily Return", f"{avg_daily_return:.4f}%")
        
        with col3:
            sharpe_ratio = (self.data['Daily_Return'].mean() / self.data['Daily_Return'].std()) * np.sqrt(252) if self.data['Daily_Return'].std() != 0 else 0
            st.metric("Sharpe Ratio", f"{sharpe_ratio:.2f}")

# Run the application
if __name__ == "__main__":
    app = MarketTrendApp()
    app.run()