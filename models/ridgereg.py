import numpy as np
import pandas as pd


def prep_features(X):
    X = X.copy()
    X.insert(
        0,
        "intercept",
        1.0,
    )
    return X


def fit(X, Y, lam):
    X=prep_features(X)
    p=X.shape[1]
    I=np.eye(p)
    I[0, 0] = 0
    beta = np.linalg.solve(
        X.T@X + lam*I,
        X.T@Y,
    )
    beta=pd.Series(
        beta,
        index=X.columns,
        name="beta",
    )
    return beta


def predict(X, beta):
    X=prep_features(X)
    predictions=X @ beta
    predictions=pd.Series(
        predictions,
        index=X.index,
        name="prediction",
    )
    return predictions