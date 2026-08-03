import numpy as np
import pandas as pd
def fit(X, Y):
    X=prep_features(X)
    beta = np.linalg.solve(
        X.T @ X,
        X.T @ Y,
    )
    beta = pd.Series(
        beta,
        index=X.columns,
        name="beta",
    )
    return beta
def predict(X, beta):
    X=prep_features(X)
    predictions = X @ beta
    predictions = pd.Series(
        predictions,
        index=X.index,
        name="prediction",
    )
    return predictions
def prep_features(X):
    X=X.copy()
    X.insert(
        0,
        "intercept",
        1.0,
    )
    return X
