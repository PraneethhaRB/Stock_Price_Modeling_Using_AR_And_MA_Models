# Stock Price Modeling Using AR & MA Models

Financial time series analysis using Autoregressive (AR), Moving Average (MA), and ARMA models.

## Overview

This project implements time series models to capture temporal dependencies in stock price data:
- **AR models**: Use past price values to predict future prices
- **MA models**: Use past forecast errors to predict future prices  
- **ARMA models**: Combine both AR and MA components

## Requirements

Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the main script:
```bash
python stock_price_model.py
```

### Using Your Own Data

Place a CSV file named `stock_data.csv` with columns:
- `Date`: Date column (will be used as index)
- `Close`: Closing price

If no file is provided, sample data will be generated automatically.

## Methodology

### 1. Stationarity Testing
- Augmented Dickey-Fuller (ADF) test to check if data is stationary
- Non-stationary data may require differencing

### 2. ACF/PACF Analysis
- **ACF (Autocorrelation Function)**: Identifies MA order (q)
  - Significant spikes indicate correlation with past errors
- **PACF (Partial Autocorrelation Function)**: Identifies AR order (p)
  - Significant spikes indicate correlation with past values

### 3. Model Selection
- Tests multiple AR, MA, and ARMA configurations
- Uses AIC (Akaike Information Criterion) and BIC (Bayesian Information Criterion)
- Lower AIC/BIC indicates better model fit with penalty for complexity

### 4. Residual Diagnostics
- Residuals should be white noise (random, uncorrelated)
- Ljung-Box test checks for autocorrelation in residuals
- Visual inspection: histogram, Q-Q plot, ACF of residuals

### 5. Model Evaluation
- Train/test split (80/20)
- Metrics: RMSE, MAE, MAPE
- Forecast visualization

## Output Files

- `acf_pacf_plots.png`: ACF and PACF plots for lag selection
- `residuals_*.png`: Residual diagnostic plots for each model
- `forecast_*.png`: Forecast vs actual price plots
- `stock_data.csv`: Generated sample data (if no input provided)

## Key Concepts

**AR(p) Model**: X_t = c + φ₁X_{t-1} + φ₂X_{t-2} + ... + φₚX_{t-p} + ε_t

**MA(q) Model**: X_t = μ + ε_t + θ₁ε_{t-1} + θ₂ε_{t-2} + ... + θ_qε_{t-q}

**ARMA(p,q) Model**: Combines both AR and MA components

## Interpretation

- **Low AIC/BIC**: Better model fit
- **White noise residuals**: Model captures all patterns
- **Low RMSE/MAE**: Better forecast accuracy
- **MAPE < 10%**: Excellent forecast accuracy
