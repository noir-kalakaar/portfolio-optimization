import yfinance as yf
import pandas as pd

def fetch_crypto_data(tickers, start_date, end_date):
    """
    Fetches adjusted close prices and daily volumes for a list of cryptocurrency tickers.
    """
    data = yf.download(tickers, start=start_date, end=end_date, progress=False)
    
    # Handle multi-index columns from yfinance
    if isinstance(data.columns, pd.MultiIndex):
        prices = data['Adj Close'] if 'Adj Close' in data.columns.levels[0] else data['Close']
        volumes = data['Volume']
    else:
        prices = data[['Adj Close'] if 'Adj Close' in data.columns else ['Close']]
        volumes = data[['Volume']]
        
    prices = prices.ffill().dropna()
    volumes = volumes.fillna(0)
    
    prices, volumes = prices.align(volumes, join='inner')
    
    return prices, volumes

def compute_returns(prices):
    """
    Computes daily linear returns.
    """
    returns = prices.pct_change().dropna()
    return returns
