import numpy as np
import pandas as pd
from src.hrp import hrp_portfolio
from src.black_litterman import black_litterman
from src.transaction_costs import estimate_transaction_costs

def run_backtest(prices, volumes, rebalance_freq='ME', initial_capital=100000, view_multiplier=2):
    """
    Backtest loop using HRP and Black-Litterman.
    """
    returns = prices.pct_change().dropna()
    dates = returns.index
    
    market_weights = pd.Series(1/len(prices.columns), index=prices.columns)
    
    portfolio_value = initial_capital
    portfolio_values = []
    
    weights = pd.Series(1/len(prices.columns), index=prices.columns)
    
    rebalance_dates = prices.resample(rebalance_freq).last().index
    
    for date in dates:
        # Earn the daily return based on the weights established at the end of the previous day
        asset_returns = returns.loc[date]
        daily_return = (weights * asset_returns).sum()
        portfolio_value *= (1 + daily_return)
        
        # Update weights due to price movement (weight drift)
        weights = weights * (1 + asset_returns)
        if weights.sum() > 0:
            weights /= weights.sum()
        else:
            weights = market_weights
        
        # Rebalance at the end of the current day, if applicable
        if date in rebalance_dates and date >= dates[60]:
            hist_returns = returns.loc[:date].iloc[-60:]
            
            try:
                hrp_weights = hrp_portfolio(hist_returns)
            except:
                hrp_weights = market_weights
                
            P = np.eye(len(prices.columns))
            Q = hrp_weights.values * hist_returns.mean().values * view_multiplier
            
            post_ret, post_cov = black_litterman(hist_returns, market_weights, P, Q)
            
            inv_cov = np.linalg.inv(post_cov.values)
            new_weights_raw = inv_cov.dot(post_ret.values)
            new_weights = pd.Series(new_weights_raw / np.sum(np.abs(new_weights_raw)), index=prices.columns)
            new_weights = new_weights.clip(lower=0)
            if new_weights.sum() > 0:
                new_weights /= new_weights.sum()
            else:
                new_weights = market_weights
            
            current_prices = prices.loc[date]
            current_volumes = volumes.loc[date]
            volatility = hist_returns.std()
            
            tc = estimate_transaction_costs(weights, new_weights, portfolio_value, current_prices, current_volumes, volatility)
            
            portfolio_value -= tc
            weights = new_weights
            
        portfolio_values.append(portfolio_value)
        
    res = pd.Series(portfolio_values, index=dates)
    
    strat_returns = res.pct_change().dropna()
    sharpe = np.sqrt(252) * strat_returns.mean() / strat_returns.std()
    
    return res, sharpe

if __name__ == "__main__":
    from src.data import fetch_crypto_data
    tickers = ['BTC-USD', 'ETH-USD', 'SOL-USD', 'ADA-USD', 'XRP-USD']
    prices, volumes = fetch_crypto_data(tickers, '2023-01-01', '2024-01-01')
    res, sharpe = run_backtest(prices, volumes)
    print(f"Final Portfolio Value: ${res.iloc[-1]:.2f}")
    print(f"Sharpe Ratio: {sharpe:.2f}")
