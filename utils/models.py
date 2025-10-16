import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class PredictiveModels:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        
    def create_features(self, data, target_col='Close', lookback=30):
        """Create features for traditional ML models"""
        df = data.copy()
        
        # Technical indicators
        df['Price_Rate_Of_Change'] = df[target_col].pct_change(periods=5)
        df['Volume_Rate_Of_Change'] = df['Volume'].pct_change(periods=5)
        df['High_Low_Pct'] = (df['High'] - df['Low']) / df['Close']
        
        # Lag features
        for i in range(1, lookback + 1):
            df[f'Close_Lag_{i}'] = df[target_col].shift(i)
            df[f'Volume_Lag_{i}'] = df['Volume'].shift(i)
        
        # Rolling statistics
        df['Rolling_Mean_7'] = df[target_col].rolling(window=7).mean()
        df['Rolling_Std_7'] = df[target_col].rolling(window=7).std()
        df['Rolling_Mean_30'] = df[target_col].rolling(window=30).mean()
        
        df = df.dropna()
        return df
    
    def train_random_forest(self, data, target_col='Close', test_size=0.2):
        """Train Random Forest model"""
        try:
            df = self.create_features(data, target_col)
            
            feature_cols = [col for col in df.columns if col not in ['Date', 'Symbol', target_col]]
            if not feature_cols:
                return None, None
                
            X = df[feature_cols]
            y = df[target_col]
            
            split_idx = int(len(X) * (1 - test_size))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
            rf_model.fit(X_train, y_train)
            
            # Predictions
            y_pred = rf_model.predict(X_test)
            
            # Metrics
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            
            self.models['random_forest'] = {
                'model': rf_model,
                'features': feature_cols,
                'metrics': {'MAE': mae, 'RMSE': rmse, 'R2': r2}
            }
            
            return y_test.values, y_pred
        except Exception as e:
            print(f"Error in Random Forest training: {e}")
            return None, None
    
    def train_linear_regression(self, data, target_col='Close', test_size=0.2):
        """Train Linear Regression model"""
        try:
            df = self.create_features(data, target_col)
            
            feature_cols = [col for col in df.columns if col not in ['Date', 'Symbol', target_col]]
            if not feature_cols:
                return None, None
                
            X = df[feature_cols]
            y = df[target_col]
            
            split_idx = int(len(X) * (1 - test_size))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            lr_model = LinearRegression()
            lr_model.fit(X_train, y_train)
            
            # Predictions
            y_pred = lr_model.predict(X_test)
            
            # Metrics
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            
            self.models['linear_regression'] = {
                'model': lr_model,
                'features': feature_cols,
                'metrics': {'MAE': mae, 'RMSE': rmse, 'R2': r2}
            }
            
            return y_test.values, y_pred
        except Exception as e:
            print(f"Error in Linear Regression training: {e}")
            return None, None
    
    def simple_forecast(self, data, periods=30):
        """Simple moving average forecast"""
        prices = data['Close'].values
        forecast = []
        
        # Use the last moving average as base
        last_ma = data['MA_30'].iloc[-1] if 'MA_30' in data.columns else prices[-1]
        trend = (prices[-1] - prices[-30]) / 30 if len(prices) > 30 else 0
        
        for i in range(periods):
            forecast.append(last_ma + (trend * (i + 1)))
        
        return forecast
    
    def predict_future(self, model_type, data, periods=30):
        """Make future predictions for trained models"""
        if model_type not in self.models:
            return None
        
        if model_type == 'random_forest' or model_type == 'linear_regression':
            # For demonstration, return the last prediction repeated
            last_prediction = data['Close'].iloc[-1]
            return [last_prediction] * periods
        
        return None