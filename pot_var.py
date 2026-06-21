import numpy as np
from scipy.stats import genpareto


def pot_var(returns, alpha=0.99, horizon=1, threshold_quantile=0.95):
    """
    EVT Peaks Over Threshold VaR.
    Fit GPD on losses above a high threshold.
    Returns a positive VaR loss.
    """

    returns = np.asarray(returns)

    if len(returns) < horizon:
        raise ValueError("Not enough observations for chosen horizon")

    cumulative_returns = np.array([
        np.sum(returns[i:i+horizon])
        for i in range(len(returns) - horizon + 1)
    ])

    losses = -cumulative_returns

    u = np.quantile(losses, threshold_quantile)

    excesses = losses[losses > u] - u

    n = len(losses)
    n_excesses = len(excesses)

    if n_excesses < 20:
        raise ValueError(
            f"Too few excesses: {n_excesses}. "
            "Lower threshold_quantile or use more data."
        )

    xi, loc, sigma = genpareto.fit(excesses, floc=0)

    if sigma <= 0:
        raise ValueError("Invalid GPD scale parameter")

    tail_prob = 1 - alpha

    if abs(xi) < 1e-8:
        var = u + sigma * np.log((n_excesses / n) / tail_prob)
    else:
        var = u + (sigma / xi) * (((n / n_excesses) * tail_prob) ** (-xi) - 1)

    return float(var)