import pandas as pd
import numpy as np
import yfinance as yf
from data import load
from analytics import metrics
from analytics import plots
from features import build
from models import ols
from models import pca
from portfolio import optimizer
from engine import backtest
from res import walk_forward
from res import est_returns
from models import ridgereg
tickers=["SPY","QQQ","IWM","TLT","GLD"]
prices=load.load(tickers, "2015-01-01", "2025-01-01")
def main():
    returns=prices.pct_change().dropna()
    covariance, eigenvals, eigenvecs=pca.fit(returns)
    print(covariance)
    print(eigenvals)
    print(eigenvecs)
    exp=eigenvals/eigenvals.sum()
    for i, value in enumerate(exp):
        print(f"PC{i+1}: {value:.2%}")
    loadings = pd.DataFrame(
        eigenvecs,
        index=returns.columns,
        columns=[f"PC{i+1}" for i in range(len(eigenvals))]
    )
    print(loadings.round(3))
    scores=pca.transform(
        returns,
        eigenvecs
    )
    #plots.plot_pc(scores, "PC1")
    print(
        scores["PC1"].corr(
            returns["SPY"]
        )
    )
    mu_min=pd.Series(
        1.0,
        index=returns.columns,
    )
    mu = est_returns.est_returns(prices, lookback=252)
    covariance = returns.cov() * 252

    weights = optimizer.mean_var(
        mu_min,
        covariance,
    )
    weights = weights.clip(lower=0)
    weights /= weights.sum()
    print(weights)
    portfolio_returns = (
        returns * weights
    ).sum(axis=1)
    equity = (1 + portfolio_returns).cumprod()
    stats = metrics.perf_metrics(
        equity,
        portfolio_returns,
    )
    print("\nMinVar")
    for name, value in stats.items():
        if name == "Sharpe Ratio":
            print(f"{name:20}: {value:.2f}")
        else:
            print(f"{name:20}: {value:.2%}")
    portfolio_returns=walk_forward.wf(
        returns,
        mu,
        lookback=252
    )
    equity=(1+portfolio_returns).cumprod()
    opt_stats=metrics.perf_metrics(equity, portfolio_returns)
    print("\nOptimized")
    for name, value in opt_stats.items():
        if name == "Sharpe Ratio":
            print(f"{name:20}: {value:.2f}")
        else:
            print(f"{name:20}: {value:.2%}")


if __name__ == "__main__":
    main()


