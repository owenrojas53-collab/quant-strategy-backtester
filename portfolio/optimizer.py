import numpy as np
import pandas as pd
def mean_var(mu, covariance, risk_av=1.0):
    n=len(mu)
    ones=np.ones((n,1))
    A11=2*risk_av*covariance.values
    A12=ones
    A21=ones.T
    A22=np.array([[0.0]])
    A=np.block([
        [A11, A12],
        [A21, A22]
    ])
    b=np.concatenate([
        mu.values,
        np.array([1.0])
    ])
    solution=np.linalg.solve(A,b)
    weights=solution[:-1]
    return pd.Series(
        weights,
        index=mu.index,
        name="weights",
    )

