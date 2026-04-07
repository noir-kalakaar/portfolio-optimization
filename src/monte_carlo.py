import numpy as np
import pandas as pd

def simulate_volatility_regimes(returns, num_simulations=100, horizon=252, regime='normal'):
    """
    Monte Carlo stress testing simulating returns under different volatility regimes.
    regime: 'low' (0.5x vol), 'normal' (1x vol), 'high' (2x vol)
    """
    mu = returns.mean().values
    cov = returns.cov().values
    
    if regime == 'low':
        cov = cov * 0.5**2
    elif regime == 'high':
        cov = cov * 2.0**2
        
    simulations = []
    
    for _ in range(num_simulations):
        # Sample daily returns
        simulated_returns = np.random.multivariate_normal(mu, cov, horizon)
        sim_df = pd.DataFrame(simulated_returns, columns=returns.columns)
        simulations.append(sim_df)
        
    return simulations
