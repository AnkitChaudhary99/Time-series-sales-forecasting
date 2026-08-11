import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
import os

def load_data(filename='sales_data.csv'):
    """Loads the sales data and sets Date as the index."""
    if not os.path.exists(filename):
        print(f"Error: {filename} not found. Please run generate_data.py first.")
        return None
        
    print(f"Loading {filename}...")
    df = pd.read_csv(filename, parse_dates=['Date'], index_col='Date')
    return df

def plot_sales_data(df):
    """Plots the raw sales data."""
    plt.figure(figsize=(14, 6))
    plt.plot(df.index, df['Sales'], label='Daily Sales', color='blue', alpha=0.6)
    plt.title('Daily Sales Over Time')
    plt.xlabel('Date')
    plt.ylabel('Sales')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('sales_over_time.png')
    print("Saved plot: sales_over_time.png")
    # plt.show() # Uncomment to show interactively

def plot_rolling_statistics(df, window=30):
    """Plots rolling mean and standard deviation."""
    rolling_mean = df['Sales'].rolling(window=window).mean()
    rolling_std = df['Sales'].rolling(window=window).std()
    
    plt.figure(figsize=(14, 6))
    plt.plot(df.index, df['Sales'], label='Original', color='blue', alpha=0.3)
    plt.plot(df.index, rolling_mean, label=f'{window}-Day Rolling Mean', color='red')
    plt.plot(df.index, rolling_std, label=f'{window}-Day Rolling Std', color='black')
    
    plt.title('Rolling Mean & Standard Deviation')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('rolling_statistics.png')
    print("Saved plot: rolling_statistics.png")

def perform_seasonal_decomposition(df):
    """Decomposes the time series into trend, seasonal, and residual components."""
    print("Performing seasonal decomposition...")
    
    # Resample to monthly data to make decomposition clearer
    monthly_sales = df['Sales'].resample('ME').sum()
    
    decomposition = seasonal_decompose(monthly_sales, model='additive')
    
    fig = decomposition.plot()
    fig.set_size_inches(12, 8)
    plt.tight_layout()
    plt.savefig('seasonal_decomposition.png')
    print("Saved plot: seasonal_decomposition.png")

if __name__ == "__main__":
    # Ensure plots look nice
    sns.set_theme(style="whitegrid")
    
    df = load_data()
    if df is not None:
        print("Data loaded successfully. Basic Info:")
        print(df.info())
        print("\nSummary Statistics:")
        print(df.describe())
        
        plot_sales_data(df)
        plot_rolling_statistics(df, window=30)
        perform_seasonal_decomposition(df)
        
        print("\nEDA completed successfully! Check the generated PNG files.")
