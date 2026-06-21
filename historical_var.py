import numpy as np


def historical_var(returns, alpha=0.99, horizon=1):
    """
    Historical VaR from cumulative log-return losses.
    Returns a positive loss VaR.
    """

    returns = np.asarray(returns)

    if len(returns) < horizon:
        raise ValueError(
            "Not enough observations for chosen horizon"
        )

    cumulative_returns = np.array([
        np.sum(returns[i:i+horizon])
        for i in range(len(returns) - horizon + 1)
    ])

    losses = -cumulative_returns

    var = np.quantile(losses, alpha)

    return float(var)