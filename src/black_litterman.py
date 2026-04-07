import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

def ledoit_wolf_shrinkage(returns):
    """
    Computes the shrunk covariance matrix using Ledoit-Wolf estimator.
    """
    lw = LedoitWolf()
    cov_shrunk = lw.fit(returns).covariance_
    return pd.DataFrame(cov_shrunk, index=returns.columns, columns=returns.columns)

def black_litterman(returns, market_weights, P, Q, tau=0.05, risk_aversion=2.5):
    """
    Black-Litterman model implementation.
    """
    # 1. Covariance matrix using Ledoit-Wolf
    cov = ledoit_wolf_shrinkage(returns)
    
    # 2. Implied equilibrium returns (Pi)
    Pi = risk_aversion * cov.dot(market_weights)
    
    # 3. View uncertainty matrix Omega (diagonal)
    Omega = np.diag(np.diag(tau * P.dot(cov).dot(P.T)))
    if np.linalg.det(Omega) == 0:
        Omega += 1e-8 * np.eye(len(Omega))
    
    # 4. Posterior expected returns
    tau_cov_inv = np.linalg.inv(tau * cov.values)
    Omega_inv = np.linalg.inv(Omega)
    
    M = np.linalg.inv(tau_cov_inv + P.T.dot(Omega_inv).dot(P))
    post_ret = M.dot(tau_cov_inv.dot(Pi.values) + P.T.dot(Omega_inv).dot(Q))
    
    post_ret_series = pd.Series(post_ret, index=returns.columns)
    
    # 5. Posterior covariance
    post_cov = cov.values + M
    post_cov_df = pd.DataFrame(post_cov, index=returns.columns, columns=returns.columns)
    
    return post_ret_series, post_cov_df
