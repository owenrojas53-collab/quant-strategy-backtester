# quant-strategy-backtester

git clone https://github.com/owenrojas53-collab/quant-strategy-backtester.git

A python framework for developing, backtesting, and evaluating and evaluating various portfolio allocation strategies. 

My project implements several statistical regression and optimization models from first principles, including OLS regression, Ridge regression, Principal Component Analysis (PCA), and Markowitz mean-variance optimization.

I evaluated various combinations of strategies using walk-forward validation to avoid any sort of look ahead bias that could be encountered in any backtesting framework. 

In the end, despite the hope I got from results marred by look-ahead bias, each method of portfolio optimization I used was at best marginally better than an equal-weights strategy. I wanted to design a project more refined than a simple buying and selling strategy since I thought it impossible to outperform the market without any information latency, so I found it interesting to focus on portfolio optimization instead. That said, the more refined price-predicting features I added (going from OLS to Ridge) ultimately made my model perform better, which made me optimistic for any future work I may do on this project. 

## Features

- Scraped historical ETF prices using yfinance
- OLS regression implemented with NumPy
- Ridge regression with feature standardization
- PCA implemented through covariance eigendecomposition
- Markowitz mean-variance portfolio optimization
- Long-only portfolio constraints
- Rolling walk-forward backtesting
- Equal-weight and minimum-variance benchmarks
- Performance analytics including:
  - CAGR
  - Annualized volatility
  - Sharpe 
  - Maximum drawdown

## Architecture


