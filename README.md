# Time-Series Sales Forecasting
**Intern ID:** CITS7725

This is a comprehensive Time-Series Sales Forecasting project built with Python. It demonstrates the ability to handle time-series data, perform Exploratory Data Analysis (EDA), extract insights, and build a predictive model using **SARIMA** (Seasonal AutoRegressive Integrated Moving Average).

## Project Overview

The goal of this project is to analyze historical sales data and forecast future sales. Accurate sales forecasting helps businesses manage inventory, allocate resources efficiently, and plan for future growth. 

This project covers the end-to-end data science lifecycle:
1.  **Data Generation:** A robust synthetic dataset with built-in trends and yearly seasonality.
2.  **Exploratory Data Analysis (EDA):** Visualizing data, understanding rolling statistics, and seasonal decomposition.
3.  **Modeling & Forecasting:** Training a statistical time-series model (SARIMA) to predict future sales and evaluating its performance.

## Files Structure
- `requirements.txt`: Lists all the necessary Python packages.
- `generate_data.py`: Generates the `sales_data.csv` dataset.
- `eda.py`: Performs data visualization and seasonal decomposition. Outputs PNG files.
- `forecast.py`: Trains the SARIMA model and generates a forecast plot.

## How to Run

1. **Install Dependencies**
   It's recommended to use a virtual environment. Install the required libraries using:
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate the Data**
   Run the data generation script to create the dataset (`sales_data.csv`):
   ```bash
   python generate_data.py
   ```

3. **Run Exploratory Data Analysis (EDA)**
   This script will analyze the data and save several plots (like `sales_over_time.png` and `seasonal_decomposition.png`):
   ```bash
   python eda.py
   ```

4. **Run the Forecasting Model**
   This script will train the SARIMA model and output the test metrics (RMSE and MAE) along with a forecast plot (`forecast_results.png`):
   ```bash
   python forecast.py
   ```

## Model Explanation (For Interviews)
For this project, we used **SARIMA** (Seasonal AutoRegressive Integrated Moving Average). 
- **Why SARIMA?** Unlike standard ARIMA, SARIMA accounts for seasonality, which is crucial for sales data (e.g., higher sales during holidays or specific seasons).
- **How it works:** It uses past values (AutoRegressive), past forecast errors (Moving Average), and differencing (Integrated) to make the data stationary, alongside seasonal components to capture repeating patterns.
- **Evaluation:** The model is evaluated on a hold-out test set using **RMSE (Root Mean Squared Error)** and **MAE (Mean Absolute Error)**. Lower values indicate better forecasting accuracy.
