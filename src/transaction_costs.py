import numpy as np
import pandas as pd

def estimate_transaction_costs(weights_prev, weights_new, portfolio_value, prices, volumes, volatility, spread=0.001, c=0.1):
    """
    Non-linear transaction cost model based on market impact.
    Cost = spread + c * volatility * sqrt(|trade_qty| / daily_volume)
    """
    target_value = weights_new * portfolio_value
    current_value = weights_prev * portfolio_value
    
    value_traded = np.abs(target_value - current_value)
    shares_traded = value_traded / prices
    
    volumes_safe = volumes.replace(0, np.nan)
    
    impact_cost_pct = c * volatility * np.sqrt(shares_traded / volumes_safe)
    impact_cost_pct = impact_cost_pct.fillna(0)
    
    total_cost_pct = spread + impact_cost_pct
    total_cost_value = (total_cost_pct * value_traded).sum()
    
    return total_cost_value
