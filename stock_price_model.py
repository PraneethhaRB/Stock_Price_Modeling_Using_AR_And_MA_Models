import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

class StockPriceModeler:
    def __init__(self, data, price_column='Close'):
        self.data = data
        self.price_column = price_column
        self.prices = data[price_column]
        self.results = {}
        
    def check_stationarity(self):
        """Perform ADF test for stationarity"""
        result = adfuller(self.prices.dropna())
        print(f"\n{'='*50}")
        print("STATIONARITY TEST (ADF)")
        print(f"{'='*50}")
        print(f"ADF Statistic: {result[0]:.4f}")
        print(f"p-value: {result[1]:.4f}")
        print(f"Critical Values:")
        for key, value in result[4].items():
            print(f"  {key}: {value:.4f}")
        print(f"Stationary: {'Yes' if result[1] < 0.05 else 'No'}")
        return result[1] < 0.05
    
    def plot_acf_pacf(self, lags=40):
        """Plot ACF and PACF for lag selection"""
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        plot_acf(self.prices.dropna(), lags=lags, ax=axes[0])
        axes[0].set_title('Autocorrelation Function (ACF)', fontsize=14)
        plot_pacf(self.prices.dropna(), lags=lags, ax=axes[1])
        axes[1].set_title('Partial Autocorrelation Function (PACF)', fontsize=14)
        plt.tight_layout()
        plt.savefig('acf_pacf_plots.png', dpi=300)
        print("\n✓ ACF/PACF plots saved as 'acf_pacf_plots.png'")
        plt.close()
    
    def fit_ar_model(self, order):
        """Fit AR model"""
        model = ARIMA(self.prices, order=(order, 0, 0))
        fitted = model.fit()
        self.results[f'AR({order})'] = fitted
        return fitted
    
    def fit_ma_model(self, order):
        """Fit MA model"""
        model = ARIMA(self.prices, order=(0, 0, order))
        fitted = model.fit()
        self.results[f'MA({order})'] = fitted
        return fitted
    
    def fit_arma_model(self, p, q):
        """Fit ARMA model"""
        model = ARIMA(self.prices, order=(p, 0, q))
        fitted = model.fit()
        self.results[f'ARMA({p},{q})'] = fitted
        return fitted
    
    def find_optimal_order(self, max_p=5, max_q=5):
        """Find optimal AR, MA, and ARMA orders using AIC/BIC"""
        print(f"\n{'='*50}")
        print("OPTIMAL ORDER SELECTION")
        print(f"{'='*50}")
        
        best_ar = {'order': 1, 'aic': np.inf, 'bic': np.inf}
        best_ma = {'order': 1, 'aic': np.inf, 'bic': np.inf}
        best_arma = {'p': 1, 'q': 1, 'aic': np.inf, 'bic': np.inf}
        
        # AR models
        print("\nAR Models:")
        for p in range(1, max_p + 1):
            try:
                fitted = self.fit_ar_model(p)
                print(f"  AR({p}): AIC={fitted.aic:.2f}, BIC={fitted.bic:.2f}")
                if fitted.aic < best_ar['aic']:
                    best_ar = {'order': p, 'aic': fitted.aic, 'bic': fitted.bic}
            except:
                continue
        
        # MA models
        print("\nMA Models:")
        for q in range(1, max_q + 1):
            try:
                fitted = self.fit_ma_model(q)
                print(f"  MA({q}): AIC={fitted.aic:.2f}, BIC={fitted.bic:.2f}")
                if fitted.aic < best_ma['aic']:
                    best_ma = {'order': q, 'aic': fitted.aic, 'bic': fitted.bic}
            except:
                continue
        
        # ARMA models
        print("\nARMA Models (selected combinations):")
        for p in range(1, min(4, max_p + 1)):
            for q in range(1, min(4, max_q + 1)):
                try:
                    fitted = self.fit_arma_model(p, q)
                    print(f"  ARMA({p},{q}): AIC={fitted.aic:.2f}, BIC={fitted.bic:.2f}")
                    if fitted.aic < best_arma['aic']:
                        best_arma = {'p': p, 'q': q, 'aic': fitted.aic, 'bic': fitted.bic}
                except:
                    continue
        
        print(f"\n{'='*50}")
        print("BEST MODELS")
        print(f"{'='*50}")
        print(f"Best AR: AR({best_ar['order']}) - AIC={best_ar['aic']:.2f}, BIC={best_ar['bic']:.2f}")
        print(f"Best MA: MA({best_ma['order']}) - AIC={best_ma['aic']:.2f}, BIC={best_ma['bic']:.2f}")
        print(f"Best ARMA: ARMA({best_arma['p']},{best_arma['q']}) - AIC={best_arma['aic']:.2f}, BIC={best_arma['bic']:.2f}")
        
        return best_ar, best_ma, best_arma
    
    def residual_diagnostics(self, model_name):
        """Perform residual diagnostics"""
        if model_name not in self.results:
            print(f"Model {model_name} not found")
            return
        
        fitted = self.results[model_name]
        residuals = fitted.resid
        
        print(f"\n{'='*50}")
        print(f"RESIDUAL DIAGNOSTICS: {model_name}")
        print(f"{'='*50}")
        print(f"Mean of residuals: {residuals.mean():.6f}")
        print(f"Std of residuals: {residuals.std():.4f}")
        
        # Ljung-Box test
        lb_test = fitted.test_serial_correlation('ljungbox')
        print(f"Ljung-Box p-value: {lb_test[0, 1, -1]:.4f}")
        
        # Plot residuals
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Residuals over time
        axes[0, 0].plot(residuals)
        axes[0, 0].axhline(y=0, color='r', linestyle='--')
        axes[0, 0].set_title(f'{model_name} - Residuals Over Time')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Residuals')
        
        # Histogram
        axes[0, 1].hist(residuals, bins=30, edgecolor='black')
        axes[0, 1].set_title('Residuals Distribution')
        axes[0, 1].set_xlabel('Residuals')
        axes[0, 1].set_ylabel('Frequency')
        
        # ACF of residuals
        plot_acf(residuals.dropna(), lags=20, ax=axes[1, 0])
        axes[1, 0].set_title('ACF of Residuals')
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title('Q-Q Plot')
        
        plt.tight_layout()
        plt.savefig(f'residuals_{model_name.replace("(", "").replace(")", "").replace(",", "_")}.png', dpi=300)
        print(f"✓ Residual plots saved")
        plt.close()
    
    def evaluate_model(self, model_name, train_size=0.8):
        """Evaluate model performance"""
        if model_name not in self.results:
            print(f"Model {model_name} not found")
            return
        
        split_idx = int(len(self.prices) * train_size)
        train = self.prices[:split_idx]
        test = self.prices[split_idx:]
        
        fitted = self.results[model_name]
        forecast = fitted.forecast(steps=len(test))
        
        mse = mean_squared_error(test, forecast)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(test, forecast)
        mape = np.mean(np.abs((test - forecast) / test)) * 100
        
        print(f"\n{'='*50}")
        print(f"MODEL EVALUATION: {model_name}")
        print(f"{'='*50}")
        print(f"AIC: {fitted.aic:.2f}")
        print(f"BIC: {fitted.bic:.2f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"MAPE: {mape:.2f}%")
        
        # Plot forecast
        plt.figure(figsize=(14, 6))
        plt.plot(range(len(train)), train, label='Train', color='blue')
        plt.plot(range(len(train), len(self.prices)), test, label='Test', color='green')
        plt.plot(range(len(train), len(self.prices)), forecast, label='Forecast', color='red', linestyle='--')
        plt.title(f'{model_name} - Forecast vs Actual')
        plt.xlabel('Time')
        plt.ylabel('Price')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'forecast_{model_name.replace("(", "").replace(")", "").replace(",", "_")}.png', dpi=300)
        print(f"✓ Forecast plot saved")
        plt.close()
        
        return {'mse': mse, 'rmse': rmse, 'mae': mae, 'mape': mape}
    
    def compare_models(self):
        """Compare all fitted models"""
        print(f"\n{'='*50}")
        print("MODEL COMPARISON")
        print(f"{'='*50}")
        print(f"{'Model':<15} {'AIC':<12} {'BIC':<12}")
        print(f"{'-'*50}")
        
        sorted_models = sorted(self.results.items(), key=lambda x: x[1].aic)
        for name, fitted in sorted_models:
            print(f"{name:<15} {fitted.aic:<12.2f} {fitted.bic:<12.2f}")
        
        print(f"\n✓ Best model by AIC: {sorted_models[0][0]}")


def load_stock_data(filepath):
    """Load stock data from CSV"""
    df = pd.read_csv(filepath, parse_dates=['Date'], index_col='Date')
    return df


def generate_sample_data(n=500):
    """Generate sample stock price data for demonstration"""
    np.random.seed(42)
    dates = pd.date_range(start='2020-01-01', periods=n, freq='D')
    
    # Generate AR(2) process
    ar_coef = [0.7, -0.2]
    prices = [100, 101]
    for i in range(2, n):
        noise = np.random.normal(0, 1)
        price = 100 + ar_coef[0] * (prices[i-1] - 100) + ar_coef[1] * (prices[i-2] - 100) + noise
        prices.append(price)
    
    df = pd.DataFrame({'Date': dates, 'Close': prices})
    df.set_index('Date', inplace=True)
    return df


if __name__ == "__main__":
    print("="*50)
    print("STOCK PRICE MODELING - AR & MA MODELS")
    print("="*50)
    
    # Load or generate data
    try:
        data = load_stock_data('stock_data.csv')
        print("\n✓ Loaded stock data from 'stock_data.csv'")
    except:
        print("\n⚠ No data file found. Generating sample data...")
        data = generate_sample_data(500)
        data.to_csv('stock_data.csv')
        print("✓ Sample data generated and saved as 'stock_data.csv'")
    
    print(f"Data shape: {data.shape}")
    print(f"Date range: {data.index[0]} to {data.index[-1]}")
    
    # Initialize modeler
    modeler = StockPriceModeler(data)
    
    # Check stationarity
    modeler.check_stationarity()
    
    # Plot ACF/PACF
    modeler.plot_acf_pacf(lags=30)
    
    # Find optimal orders
    best_ar, best_ma, best_arma = modeler.find_optimal_order(max_p=5, max_q=5)
    
    # Fit best models
    best_ar_model = f"AR({best_ar['order']})"
    best_ma_model = f"MA({best_ma['order']})"
    best_arma_model = f"ARMA({best_arma['p']},{best_arma['q']})"
    
    # Residual diagnostics
    modeler.residual_diagnostics(best_ar_model)
    modeler.residual_diagnostics(best_ma_model)
    modeler.residual_diagnostics(best_arma_model)
    
    # Evaluate models
    modeler.evaluate_model(best_ar_model)
    modeler.evaluate_model(best_ma_model)
    modeler.evaluate_model(best_arma_model)
    
    # Compare all models
    modeler.compare_models()
    
    print(f"\n{'='*50}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*50}")
    print("Generated files:")
    print("  - acf_pacf_plots.png")
    print("  - residuals_*.png (for each model)")
    print("  - forecast_*.png (for each model)")
    print("  - stock_data.csv (if generated)")
