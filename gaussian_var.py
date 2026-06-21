import numpy as np
from scipy.stats import norm


def gaussian_var(returns, alpha=0.99, horizon=1):
    """
    Parametric Gaussian VaR from log returns.
    Returns a positive loss VaR.
    """

    returns = np.asarray(returns)

    mu = np.mean(returns)

    sigma = np.std(returns, ddof=1)

    mu_h = horizon * mu

    sigma_h = np.sqrt(horizon) * sigma

    quantile = mu_h + sigma_h * norm.ppf(1 - alpha)

    var = -quantile

    return float(var)