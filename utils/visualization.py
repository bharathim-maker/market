import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

class MarketVisualizations:
    def __init__(self):
        self.color_scheme = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e',
            'success': '#2ca02c',
            'danger': '#d62728',
            'warning': '#ffbb78',
            'info': '#98df8a'
        }
    
    def create_price_chart(self, data, title="Price History"):
        """Create interactive price chart with moving averages"""
        fig = go.Figure()
        
        # Candlestick chart
        fig.add_trace(go.Candlestick(
            x=data['Date'],
            open=data['Open'],
            high=data['High'],
            low=data['Low'],
            close=data['Close'],
            name='OHLC'
        ))
        
        # Moving averages
        if 'MA_7' in data.columns:
            fig.add_trace(go.Scatter(
                x=data['Date'],
                y=data['MA_7'],
                line=dict(color=self.color_scheme['warning'], width=2),
                name='7-Day MA'
            ))
        
        if 'MA_30' in data.columns:
            fig.add_trace(go.Scatter(
                x=data['Date'],
                y=data['MA_30'],
                line=dict(color=self.color_scheme['danger'], width=2),
                name='30-Day MA'
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Date',
            yaxis_title='Price',
            template='plotly_white',
            height=500
        )
        
        return fig
    
    def create_volume_chart(self, data, title="Trading Volume"):
        """Create volume chart"""
        fig = go.Figure()
        
        colors = ['red' if row['Close'] < row['Open'] else 'green' 
                 for _, row in data.iterrows()]
        
        fig.add_trace(go.Bar(
            x=data['Date'],
            y=data['Volume'],
            marker_color=colors,
            name='Volume'
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Date',
            yaxis_title='Volume',
            template='plotly_white',
            height=300
        )
        
        return fig
    
    def create_returns_distribution(self, data, title="Daily Returns Distribution"):
        """Create distribution of daily returns"""
        fig = px.histogram(
            data, 
            x='Daily_Return',
            nbins=50,
            title=title,
            color_discrete_sequence=[self.color_scheme['primary']]
        )
        
        fig.update_layout(
            xaxis_title='Daily Return',
            yaxis_title='Frequency',
            template='plotly_white',
            height=400
        )
        
        return fig
    
    def create_forecast_chart(self, historical_data, forecast_data, model_name, future_periods=30):
        """Create forecast visualization"""
        fig = go.Figure()
        
        # Historical data
        fig.add_trace(go.Scatter(
            x=historical_data['Date'],
            y=historical_data['Close'],
            mode='lines',
            name='Historical',
            line=dict(color=self.color_scheme['primary'], width=2)
        ))
        
        # For simple forecast
        last_date = historical_data['Date'].iloc[-1]
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=future_periods,
            freq='D'
        )
        
        fig.add_trace(go.Scatter(
            x=future_dates,
            y=forecast_data,
            mode='lines',
            name='Forecast',
            line=dict(color=self.color_scheme['success'], width=2, dash='dash')
        ))
        
        fig.update_layout(
            title=f'{model_name} Forecast',
            xaxis_title='Date',
            yaxis_title='Price',
            template='plotly_white',
            height=500
        )
        
        return fig
    
    def create_model_comparison(self, metrics_dict, title="Model Performance Comparison"):
        """Create model performance comparison chart"""
        models = list(metrics_dict.keys())
        metrics = list(metrics_dict[models[0]].keys())
        
        fig = make_subplots(
            rows=1, 
            cols=len(metrics),
            subplot_titles=metrics
        )
        
        for i, metric in enumerate(metrics):
            values = [metrics_dict[model][metric] for model in models]
            
            fig.add_trace(
                go.Bar(
                    x=models,
                    y=values,
                    name=metric,
                    marker_color=[self.color_scheme['primary'], 
                                 self.color_scheme['secondary'],
                                 self.color_scheme['success']]
                ),
                row=1, col=i+1
            )
        
        fig.update_layout(
            title=title,
            template='plotly_white',
            height=400,
            showlegend=False
        )
        
        return fig
    
    def create_correlation_heatmap(self, data, title="Feature Correlation Heatmap"):
        """Create correlation heatmap"""
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        corr_matrix = data[numeric_cols].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            hoverongaps=False,
            hovertemplate='Correlation between %{x} and %{y}: %{z:.3f}<extra></extra>'
        ))
        
        fig.update_layout(
            title=title,
            template='plotly_white',
            height=600
        )
        
        return fig