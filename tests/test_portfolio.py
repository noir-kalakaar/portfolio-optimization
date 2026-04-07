import numpy as np
import pandas as pd
import pytest
from src.hrp import hrp_portfolio
from src.black_litterman import black_litterman
from src.transaction_costs import estimate_transaction_costs
from src.monte_carlo import simulate_volatility_regimes

def test_hrp_weights_sum_to_one():
    np.random.seed(42)
    returns = pd.DataFrame(np.random.randn(100, 5), columns=['A', 'B', 'C', 'D', 'E'])
    weights = hrp_portfolio(returns)
    assert np.isclose(weights.sum(), 1.0)
    assert (weights >= 0).all()

def test_black_litterman():
    np.random.seed(42)
    returns = pd.DataFrame(np.random.randn(100, 3), columns=['A', 'B', 'C'])
    market_weights = pd.Series([0.4, 0.4, 0.2], index=['A', 'B', 'C'])
    P = np.eye(3)
    Q = np.array([0.05, 0.03, 0.02])
    
    post_ret, post_cov = black_litterman(returns, market_weights, P, Q)
    assert len(post_ret) == 3
    assert post_cov.shape == (3, 3)

def test_transaction_costs():
    weights_prev = pd.Series([0.5, 0.5])
    weights_new = pd.Series([0.6, 0.4])
    portfolio_value = 100000
    prices = pd.Series([100, 50])
    volumes = pd.Series([1000000, 500000])
    volatility = pd.Series([0.02, 0.03])
    
    tc = estimate_transaction_costs(weights_prev, weights_new, portfolio_value, prices, volumes, volatility, spread=0.001, c=0.1)
    
    assert tc > 0
    assert tc > 20

def test_monte_carlo():
    np.random.seed(42)
    returns = pd.DataFrame(np.random.randn(100, 2), columns=['A', 'B'])
    simulations = simulate_volatility_regimes(returns, num_simulations=5, horizon=10, regime='high')
    assert len(simulations) == 5
    assert simulations[0].shape == (10, 2)
