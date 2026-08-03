import numpy as np
import pandas as pd
def fit(returns):
    covariance=returns.cov()
    eigenvals, eigenvecs=np.linalg.eigh(covariance)
    order=np.argsort(eigenvals)[::-1]
    eigenvals=eigenvals[order]
    eigenvecs=eigenvecs[:, order]
    return covariance, eigenvals, eigenvecs
def transform(returns, eigenvecs):
    scores=returns@eigenvecs
    scores.columns = [
        f"PC{i+1}"
        for i in range(scores.shape[1])
    ]
    return scores


