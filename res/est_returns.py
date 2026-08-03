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
from models import ridgereg
tickers=["SPY","QQQ","IWM","TLT","GLD"]
prices=load.load(tickers, "2015-01-01", "2025-01-01")
def est_returns(prices, lookback=504, lam=1):
    pred_returns = {}
    for ticker in prices.columns:
        X = build.build_features(prices, ticker)
        y = build.build_target(prices, ticker)
        dataset = X.copy()
        dataset["target"] = y
        dataset = dataset.dropna()
        X = dataset.drop(columns="target")
        y = dataset["target"]
        predictions = []
        prediction_dates = []
        for i in range(lookback, len(X)):
            X_train = X.iloc[i - lookback:i]
            y_train = y.iloc[i - lookback:i]
            X_today = X.iloc[[i]]
            means=X_train.mean()
            stds=X_train.std()
            X_train = (X_train-means)/stds
            X_today = (X_today-means)/stds
            beta=ridgereg.fit(X_train, y_train, lam)
            pred=ridgereg.predict(X_today, beta)
            predictions.append(pred.iloc[0])
            prediction_dates.append(X.index[i])
            print(beta)
        pred_returns[ticker] = pd.Series(
            predictions,
            index=prediction_dates,
        )
    mu = pd.DataFrame(pred_returns)
    return mu