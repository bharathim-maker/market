import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DataLoader:
    def __init__(self):
        self.available_datasets = {
            'stock': ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN'],
            'crypto': ['BTC-USD', 'ETH-USD', 'ADA-USD'],
            'sample': ['Sample Stock Data']
        }
    
    def load_stock_data(self, symbol, period='2y'):
        """Load stock data from Yahoo Finance"""
        try:
            stock = yf.Ticker(symbol)
            data = stock.history(period=period)
            data = data.reset_index()
            data['Symbol'] = symbol
            return data
        except Exception as e:
            print(f"Error loading data for {symbol}: {e}")
            return None
    
    def load_crypto_data(self, symbol, period='2y'):
        """Load cryptocurrency data"""
        return self.load_stock_data(symbol, period)
    
    def generate_sample_data(self):
        """Generate synthetic sample data for demonstration"""
        dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='D')
        np.random.seed(42)
        
        # Generate trend with seasonality and noise
        trend = np.linspace(100, 200, len(dates))
        seasonal = 10 * np.sin(2 * np.pi * np.arange(len(dates)) / 365)
        noise = np.random.normal(0, 5, len(dates))
        
        prices = trend + seasonal + noise
        volumes = np.random.normal(1000000, 200000, len(dates))
        
        data = pd.DataFrame({
            'Date': dates,
            'Open': prices,
            'High': prices + np.random.uniform(1, 5, len(dates)),
            'Low': prices - np.random.uniform(1, 5, len(dates)),
            'Close': prices,
            'Volume': volumes,
            'Symbol': 'SAMPLE'
        })
        
        return data
    
    def load_data(self, data_type, symbol, period='2y'):
        """Main data loading function"""
        if data_type == 'stock':
            return self.load_stock_data(symbol, period)
        elif data_type == 'crypto':
            return self.load_crypto_data(symbol, period)
        elif data_type == 'sample':
            return self.generate_sample_data()
        else:
            return None
    
    def preprocess_data(self, data):
        """Preprocess the loaded data"""
        if data is None or data.empty:
            return None
        
        # Ensure Date column is datetime
        if 'Date' in data.columns:
            data['Date'] = pd.to_datetime(data['Date'])
        elif 'index' in data.columns:
            data['Date'] = pd.to_datetime(data['index'])
            data = data.drop('index', axis=1)
        
        # Calculate additional features
        data['Daily_Return'] = data['Close'].pct_change()
        data['Price_Change'] = data['Close'].diff()
        data['MA_7'] = data['Close'].rolling(window=7).mean()
        data['MA_30'] = data['Close'].rolling(window=30).mean()
        data['Volatility'] = data['Daily_Return'].rolling(window=30).std()
        
        # Remove NaN values
        data = data.dropna()
        
        return data