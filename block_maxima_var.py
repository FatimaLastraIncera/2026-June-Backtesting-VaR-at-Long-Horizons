import numpy as np
from scipy.stats import genextreme


def block_maxima_var(
    returns,
    alpha=0.99,
    horizon=1,
    block_size=20
):
    """
    EVT Block Maxima VaR using GEV distribution.

    Parameters
    ----------
    returns : array-like
        Log returns.
    alpha : float
        Confidence level.
    horizon : int
        Unused for now (kept for API consistency).
    block_size : int
        Number of observations per block.

    Returns
    -------
    float
        Positive VaR estimate.
    """

    returns = np.asarray(returns)

    losses = -returns

    n_blocks = len(losses) // block_size

    if n_blocks < 5:
        raise ValueError(
            "Not enough blocks for reliable GEV estimation"
        )

    trimmed = losses[:n_blocks * block_size]

    blocks = trimmed.reshape(n_blocks, block_size)

    block_maxima = blocks.max(axis=1)

    # scipy convention:
    # c = -xi
    c, loc, scale = genextreme.fit(block_maxima)

    alpha_gev = 1 - block_size * (1 - alpha)

    if not (0 < alpha_gev < 1):
        raise ValueError(
            f"Invalid alpha_gev={alpha_gev:.4f}. "
            "Decrease block_size or lower alpha."
        )

    var = genextreme.ppf(
        alpha_gev,
        c,
        loc=loc,
        scale=scale
    )

    return float(var)