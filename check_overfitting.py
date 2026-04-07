import pandas as pd
from src.backtest import run_backtest
from src.data import fetch_crypto_data

def evaluate():
    crypto_tickers = ['BTC-USD', 'ETH-USD', 'SOL-USD', 'ADA-USD', 'XRP-USD']
    crypto_tickers_2019 = ['BTC-USD', 'ETH-USD', 'LTC-USD', 'ADA-USD', 'XRP-USD'] # SOL didn't exist in 2019
    trad_tickers = ['SPY', 'QQQ', 'GLD', 'TLT']
    
    scenarios = [
        {"name": "Crypto Choppy Year 2019", "tickers": crypto_tickers_2019, "start": "2019-01-01", "end": "2020-01-01", "mult": 2},
        {"name": "Crypto Bear Market 2022", "tickers": crypto_tickers, "start": "2022-01-01", "end": "2023-01-01", "mult": 2},
        {"name": "Crypto Bull Market 2023 (Baseline)", "tickers": crypto_tickers, "start": "2023-01-01", "end": "2024-01-01", "mult": 2},
        {"name": "Traditional Assets Flat 2015", "tickers": trad_tickers, "start": "2015-01-01", "end": "2016-01-01", "mult": 2},
        {"name": "Traditional Assets Avg 2016", "tickers": trad_tickers, "start": "2016-01-01", "end": "2017-01-01", "mult": 2},
        {"name": "Traditional Assets 2023", "tickers": trad_tickers, "start": "2023-01-01", "end": "2024-01-01", "mult": 2},
        {"name": "Traditional Assets 2022", "tickers": trad_tickers, "start": "2022-01-01", "end": "2023-01-01", "mult": 2},
    ]
    
    print(f"{'Scenario':<45} | {'Final Value':<15} | {'Sharpe Ratio'}")
    print("-" * 80)
    
    for sc in scenarios:
        prices, volumes = fetch_crypto_data(sc['tickers'], sc['start'], sc['end'])
        
        # In case some traditional assets don't have volume data in the same way, handle gracefully
        # yfinance usually has volume for ETFs too
        res, sharpe = run_backtest(prices, volumes, view_multiplier=sc['mult'])
        
        val = res.iloc[-1]
        print(f"{sc['name']:<45} | ${val:<14.2f} | {sharpe:.2f}")

if __name__ == "__main__":
    evaluate()
