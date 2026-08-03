import pandas as pd
from portfolio import optimizer
from models import ols
def wf(returns, mu, lookback=252):
    portfolio_returns=[]
    dates=[]
    for date in mu.index:
        if date not in returns.index:
            continue
        i =returns.index.get_loc(date)
        if i <lookback or i>=len(returns)-1:
            continue
        train=returns.iloc[i-lookback:i]
        covariance=train.cov() * 252
        mu_today=mu.loc[date]
        weights = optimizer.mean_var(
            mu_today,
            covariance,
        )
        weights = weights.clip(lower=0)
        weights /= weights.sum()
        tomorrow = returns.iloc[i + 1]
        portfolio_returns.append(
            (weights * tomorrow).sum()
        )
        dates.append(tomorrow.name)
    return pd.Series(
        portfolio_returns,
        index=dates,
    )