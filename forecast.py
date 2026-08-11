import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
import os

# Ignore harmless warnings from statsmodels
warnings.filterwarnings("ignore")

def load_data(filename='sales_data.csv'):
    """Loads and resamples the data to weekly frequency for smoother forecasting."""
    if not os.path.exists(filename):
        print(f"Error: {filename} not found. Please run generate_data.py first.")
        return None
        
    df = pd.read_csv(filename, parse_dates=['Date'], index_col='Date')
    
    # Resample to weekly data ('W-MON' means weekly frequency, starting on Mondays)
    # This reduces noise and speeds up training
    weekly_sales = df.resample('W-MON').mean()
    return weekly_sales

def train_test_split(df, test_size=0.2):
    """Splits data into train and test sets sequentially."""
    split_idx = int(len(df) * (1 - test_size))
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    return train, test

def build_and_train_model(train_data):
    """Builds and trains a SARIMA model."""
    print("Training SARIMA model... This might take a moment.")
    
    # SARIMA parameters (p,d,q) x (P,D,Q,s)
    # For weekly data with yearly seasonality, s=52
    # These parameters are chosen heuristically for this synthetic dataset
    order = (1, 1, 1)          # (p, d, q)
    seasonal_order = (1, 1, 0, 52) # (P, D, Q, s)
    
    model = SARIMAX(train_data['Sales'], 
                    order=order, 
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False)
    
    fitted_model = model.fit(disp=False)
    print("Model training completed.")
    print(fitted_model.summary().tables[1])
    return fitted_model

def evaluate_and_forecast(fitted_model, train_data, test_data):
    """Forecasts the test period and evaluates metrics."""
    print(f"\nForecasting for {len(test_data)} weeks...")
    
    # Predict the test set
    predictions = fitted_model.predict(start=len(train_data), 
                                       end=len(train_data) + len(test_data) - 1, 
                                       dynamic=False)
    predictions.index = test_data.index
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(test_data['Sales'], predictions))
    mae = mean_absolute_error(test_data['Sales'], predictions)
    
    print(f"Model Evaluation Results:")
    print(f"RMSE (Root Mean Squared Error): {rmse:.2f}")
    print(f"MAE (Mean Absolute Error): {mae:.2f}")
    
    # Plot results
    plt.figure(figsize=(12, 6))
    plt.plot(train_data.index, train_data['Sales'], label='Training Data')
    plt.plot(test_data.index, test_data['Sales'], label='Actual Test Data')
    plt.plot(predictions.index, predictions, label='SARIMA Predictions', color='red')
    
    plt.title('SARIMA Model Sales Forecast vs Actuals')
    plt.xlabel('Date')
    plt.ylabel('Weekly Average Sales')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('forecast_results.png')
    print("Saved forecast plot to: forecast_results.png")

if __name__ == "__main__":
    df = load_data()
    if df is not None:
        train, test = train_test_split(df, test_size=0.15) # Last 15% for testing
        print(f"Training data size: {len(train)} weeks")
        print(f"Test data size: {len(test)} weeks")
        
        model = build_and_train_model(train)
        evaluate_and_forecast(model, train, test)
