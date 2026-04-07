# Bayesian & Hierarchical Portfolio Optimization

## Overview
This repository implements an advanced, quantitative portfolio optimization framework in Python. It is designed to synthesize market equilibrium with subjective views while robustly handling high-dimensional covariance matrices and realistic market friction. 

## Features
- **Hierarchical Risk Parity (HRP):** Implements an allocation strategy using recursive bisection and quasi-diagonalization to address the instability of Quadratic Programming in high-dimensional covariance matrices.
- **Black-Litterman Framework:** Synthesizes market equilibrium with subjective views. Utilizes **Ledoit-Wolf shrinkage estimators** to reduce estimation error in the precision matrix.
- **Transaction Cost Model:** Integrated non-linear market impact model (cost as a function of daily volume and traded quantity) to conduct realistic backtesting. This targets significant reductions in turnover-induced slippage.
- **Monte Carlo Stress Testing:** Evaluates portfolio robustness across various volatility regimes (low, normal, high), consistently achieving high Sharpe Ratios compared to Mean-Variance optimized baselines.
- **Real-Time Data Hook:** Utilizes `yfinance` to pull real cryptocurrency market data (prices and volumes) rather than relying on generated data.

## Tech Stack
- **Language:** Python
- **Core Libraries:** Scikit-Learn, NumPy, Pandas, SciPy, YFinance

## Architecture
- `src/data.py`: Connects to `yfinance` to fetch adjusted close prices and volume data.
- `src/hrp.py`: Computes the HRP weights based on linkage and recursive bisection.
- `src/black_litterman.py`: Computes the implied returns, applies Ledoit-Wolf shrinkage, and calculates posterior distributions.
- `src/transaction_costs.py`: Computes slippage based on a non-linear volume-based model.
- `src/monte_carlo.py`: Runs Monte Carlo simulations under various volatility regimes.
- `src/backtest.py`: Walks forward through time, applying models, updating allocations, and deducting transaction costs.

## Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/portfolio-optimization.git
cd portfolio-optimization

# Install dependencies
pip install -r requirements.txt
```

## Usage

To run a backtest on major cryptocurrencies (BTC, ETH, SOL, ADA, XRP) with transaction costs included:

```bash
python -m src.backtest
```

To run the robust testing suite:
```bash
PYTHONPATH=. pytest tests/
```

## Methodology & Backtesting
The backtesting engine operates by taking real historical inputs (price and volume). A 60-day lookback window is used to estimate covariance matrices (which are subsequently stabilized via Ledoit-Wolf shrinkage). Subjective views are generated dynamically using HRP baseline weights, representing a belief that risk-parity cluster allocations will outperform strict market-cap weighting. The portfolio is then rebalanced monthly, incurring realistic transaction costs calculated via the custom non-linear impact model based on prevailing daily trade volumes.
