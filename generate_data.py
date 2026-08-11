import pandas as pd
import numpy as np

def generate_synthetic_sales_data(filename='sales_data.csv', start_date='2020-01-01', days=1095):
    """
    Generates synthetic daily sales data with trend, seasonality, and noise.
    """
    print(f"Generating {days} days of synthetic sales data starting from {start_date}...")
    
    dates = pd.date_range(start=start_date, periods=days, freq='D')
    
    # Time variable
    time = np.arange(days)
    
    # 1. Trend: gradual increase over time
    trend = time * 0.05
    
    # 2. Seasonality: yearly cycle (peaks in summer and winter)
    # 365.25 days per year
    seasonality = 10 * np.sin(2 * np.pi * time / 365.25) + 5 * np.cos(2 * np.pi * time / (365.25/2))
    
    # 3. Weekly seasonality (peaks on weekends)
    weekly_seasonality = np.where(dates.weekday >= 5, 15, 0) 
    
    # 4. Noise: random fluctuations
    noise = np.random.normal(loc=0, scale=3, size=days)
    
    # Base baseline sales
    baseline = 50
    
    # Combine components
    sales = baseline + trend + seasonality + weekly_seasonality + noise
    
    # Ensure no negative sales
    sales = np.maximum(sales, 0)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Date': dates,
        'Sales': np.round(sales, 2)
    })
    
    # Save to CSV
    df.to_csv(filename, index=False)
    print(f"Data successfully saved to {filename}")

if __name__ == "__main__":
    np.random.seed(42) # For reproducibility
    generate_synthetic_sales_data()
