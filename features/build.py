import pandas as pd
import numpy as np
def build_features(prices, ticker):
    X=pd.DataFrame(index=prices.index)
    X["Momentum"]=prices[ticker].pct_change(252)
    X["Volatility"]=(
        prices[ticker]
        .pct_change()
        .rolling(20)
        .std()
    )
    ma50=prices[ticker].rolling(50).mean()
    X["Distance_MA"]=(
        prices[ticker]-ma50
    )/ma50
    R=prices[ticker].pct_change().shift(-1)
    return X
def build_target(prices, ticker):
    Y=(
        prices[ticker]
        .pct_change()
        .shift(-1)
    )
    return Y