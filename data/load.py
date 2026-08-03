import yfinance as yf
import pandas as pd

def load(tickers, start, end):
    prices=yf.download(
        tickers, 
        start=start,
        end=end,
        progress=False,
        auto_adjust=True
    )["Close"]

    return prices