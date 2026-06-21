import numpy as np
from scipy.stats import norm, t
from arch import arch_model


def garch_var(returns, alpha=0.99, horizon=1):

    returns = np.asarray(returns)

    am = arch_model(
        returns * 100,
        vol="GARCH",
        p=1,
        q=1,
        dist="normal",
        mean="Constant"
    )

    res = am.fit(disp="off")

    if res.convergence_flag != 0:

        print("[WARNING] GARCH did not converge")

        return np.nan

    alpha_hat = res.params["alpha[1]"]
    beta_hat = res.params["beta[1]"]

    persistence = alpha_hat + beta_hat

    if persistence > 1.01:
        print(f"[WARNING] Explosive GARCH: alpha + beta = {persistence:.4f}")
        return np.nan

    if persistence > 0.995:
        print(f"[WARNING] Highly persistent GARCH: alpha + beta = {persistence:.4f}")

    forecast = res.forecast(horizon=horizon)

    variances = forecast.variance.iloc[-1].values
    means = forecast.mean.iloc[-1].values

    mu_h = np.sum(means)

    sigma_h = np.sqrt(np.sum(variances))

    z = norm.ppf(1 - alpha)

    var_scaled = mu_h + sigma_h * z

    var = -var_scaled / 100

    return var



def garch_var_student(returns, alpha=0.99, horizon=1):
    """
    GARCH(1,1) Student-t VaR.

    Parameters
    ----------
    returns : array-like
        Log returns.
    alpha : float
        Confidence level.
    horizon : int
        Forecast horizon.

    Returns
    -------
    float
        Positive VaR (loss).
    """

    returns = np.asarray(returns)

    am = arch_model(
        returns * 100,
        vol="GARCH",
        p=1,
        q=1,
        dist="t",
        mean="Constant"
    )

    res = am.fit(disp="off")

    # Convergence check
    if res.convergence_flag != 0:

        print("[WARNING] GARCH-t did not converge")

        return np.nan

    # Stationarity check
    alpha_hat = res.params["alpha[1]"]
    beta_hat = res.params["beta[1]"]

    persistence = alpha_hat + beta_hat

    if persistence > 1.01:
        print(f"[WARNING] Explosive GARCH: alpha + beta = {persistence:.4f}")
        return np.nan

    if persistence > 0.995:
        print(f"[WARNING] Highly persistent GARCH: alpha + beta = {persistence:.4f}")

    # Forecast
    forecast = res.forecast(horizon=horizon)

    variances = forecast.variance.iloc[-1].values
    means = forecast.mean.iloc[-1].values

    # Aggregate horizon moments
    mu_h = np.sum(means)

    sigma_h = np.sqrt(np.sum(variances))

    # Degrees of freedom
    nu = res.params["nu"]

    # STANDARDIZED Student-t quantile
    q = t.ppf(1 - alpha, df=nu)
    q *= np.sqrt((nu - 2) / nu)

    # VaR
    var_scaled = mu_h + sigma_h * q

    var = -var_scaled / 100

    return var