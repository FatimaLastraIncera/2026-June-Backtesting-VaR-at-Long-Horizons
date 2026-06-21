import numpy as np
from scipy.stats import chi2

def kupiec_test(violations, alpha):
    violations = np.asarray(violations).astype(int)

    T = len(violations)
    x = int(np.sum(violations))

    p = 1 - alpha
    p_hat = x / T

    eps = 1e-10
    p_hat_safe = np.clip(p_hat, eps, 1 - eps)

    ll_null = (T - x) * np.log(1 - p) + x * np.log(p)
    ll_alt = (T - x) * np.log(1 - p_hat_safe) + x * np.log(p_hat_safe)

    LR_pof = -2 * (ll_null - ll_alt)
    p_value = 1 - chi2.cdf(LR_pof, df=1)

    return {
        "T": T,
        "x": x,
        "expected_rate": p,
        "observed_rate": p_hat,
        "LR_pof": LR_pof,
        "p_value": p_value
    }
    



def christoffersen_test(violations, alpha):

    v = np.asarray(violations).astype(int)
    T = len(v)

    n00 = n01 = n10 = n11 = 0

    for t in range(1, T):
        if v[t-1] == 0 and v[t] == 0:
            n00 += 1
        elif v[t-1] == 0 and v[t] == 1:
            n01 += 1
        elif v[t-1] == 1 and v[t] == 0:
            n10 += 1
        elif v[t-1] == 1 and v[t] == 1:
            n11 += 1

    eps = 1e-10

    pi0 = n01 / (n00 + n01) if (n00 + n01) > 0 else eps
    pi1 = n11 / (n10 + n11) if (n10 + n11) > 0 else eps
    pi = (n01 + n11) / (T - 1)

    pi0 = np.clip(pi0, eps, 1 - eps)
    pi1 = np.clip(pi1, eps, 1 - eps)
    pi  = np.clip(pi,  eps, 1 - eps)


    ll_null = (
        (n00 + n10) * np.log(1 - pi) +
        (n01 + n11) * np.log(pi)
    )

    ll_alt = (
        n00 * np.log(1 - pi0) +
        n01 * np.log(pi0) +
        n10 * np.log(1 - pi1) +
        n11 * np.log(pi1)
    )

    LR_ind = -2 * (ll_null - ll_alt)
    p_value_ind = 1 - chi2.cdf(LR_ind, df=1)

    # =========================
    # 4. Kupiec (reuse)
    # =========================
    p = 1 - alpha
    x = np.sum(v)

    p_hat = x / T
    p_hat_safe = np.clip(p_hat, eps, 1 - eps)

    ll_null_pof = (T - x) * np.log(1 - p) + x * np.log(p)
    ll_alt_pof  = (T - x) * np.log(1 - p_hat_safe) + x * np.log(p_hat_safe)

    LR_pof = -2 * (ll_null_pof - ll_alt_pof)

    # =========================
    # 5. Conditional Coverage
    # =========================
    LR_cc = LR_pof + LR_ind
    p_value_cc = 1 - chi2.cdf(LR_cc, df=2)

    return {
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,

        "pi0": pi0,
        "pi1": pi1,
        "pi": pi,

        "LR_ind": LR_ind,
        "p_value_ind": p_value_ind,

        "LR_pof": LR_pof,
        "LR_cc": LR_cc,
        "p_value_cc": p_value_cc,
    }
    
    
import numpy as np
from scipy.stats import chi2

def tuff_test(violations, alpha):
    v = np.asarray(violations).astype(int)

    p = 1 - alpha

    idx = np.where(v == 1)[0]

    if len(idx) == 0:
        return {"LR_tuff": np.nan, "p_value": np.nan, "P": None}

    P = idx[0] + 1  # first failure time

    p_hat = 1 / P
    eps = 1e-10
    p_hat = np.clip(p_hat, eps, 1 - eps)

    ll_null = (P - 1) * np.log(1 - p) + np.log(p)
    ll_alt  = (P - 1) * np.log(1 - p_hat) + np.log(p_hat)

    LR_tuff = -2 * (ll_null - ll_alt)
    p_value = 1 - chi2.cdf(LR_tuff, df=1)

    return {
        "P": P,
        "LR_tuff": LR_tuff,
        "p_value": p_value
    }
    
    
def duration_test(violations, alpha):
    v = np.asarray(violations).astype(int)

    idx = np.where(v == 1)[0]

    if len(idx) < 2:
        return {"LR_dur": np.nan, "p_value": np.nan, "durations": []}

    durations = np.diff(np.insert(idx, 0, -1))
    p = 1 - alpha

    LR = 0.0
    eps = 1e-10

    for P in durations:
        p_hat = 1 / P
        p_hat = np.clip(p_hat, eps, 1 - eps)

        ll_null = (P - 1) * np.log(1 - p) + np.log(p)
        ll_alt  = (P - 1) * np.log(1 - p_hat) + np.log(p_hat)

        LR += -2 * (ll_null - ll_alt)

    p_value = 1 - chi2.cdf(LR, df=len(durations))

    return {
        "durations": durations,
        "LR_dur": LR,
        "p_value": p_value
    }
    
    
def lopez_loss(returns, var_series):
    returns = np.asarray(returns)
    var_series = np.asarray(var_series)

    losses = -returns

    loss = np.where(
        losses > var_series,
        1 + (losses - var_series) ** 2,
        0
    )

    return np.mean(loss)



def monte_carlo_kupiec(violations, alpha, n_sim=10000, seed=42):
    rng = np.random.default_rng(seed)

    v = np.asarray(violations).astype(int)
    T = len(v)
    p = 1 - alpha

    LR_obs = kupiec_test(v, alpha)["LR_pof"]

    LR_sim = []

    sims = rng.binomial(1, p, size=(n_sim, T))
    LR_sim = np.array([kupiec_test(sim, alpha)["LR_pof"] for sim in sims])

    LR_sim = np.array(LR_sim)

    p_mc = (np.sum(LR_sim >= LR_obs) + 1) / (len(LR_sim) + 1)

    return {
        "LR_obs": LR_obs,
        "p_value_mc": p_mc
    }
    
    
    
    
#### OTHER


import numpy as np
from scipy.stats import kstest
from statsmodels.stats.diagnostic import acorr_ljungbox

def pit_transform(returns, mu, sigma):
    from scipy.stats import norm
    z = norm.cdf((returns - mu) / sigma)
    return z


def pit_tests(z, lags=10):
    z = np.asarray(z)

    # --- Uniformity ---
    ks_stat, ks_pvalue = kstest(z, 'uniform')

    # --- Independence ---
    lb_stat, lb_pvalue = acorr_ljungbox(z, lags=[lags], return_df=False)

    return {
        "KS_stat": ks_stat,
        "KS_pvalue": ks_pvalue,
        "LB_stat": lb_stat[0],
        "LB_pvalue": lb_pvalue[0]
    }
    
    
    
def multi_var_tests(returns, var_func, alphas, window):
    """
    var_func: function (returns_window, alpha) -> VaR
    """
    results = {}

    for alpha in alphas:
        var = np.full(len(returns), np.nan)

        for t in range(window, len(returns)):
            var[t] = var_func(returns[t-window:t], alpha)

        mask = ~np.isnan(var)

        v = (returns[mask] < -var[mask]).astype(int)

        results[alpha] = {
            "kupiec": kupiec_test(v, alpha),
            "christoffersen": christoffersen_test(v, alpha)
        }

    return results



def monte_carlo_test(stat_func, violations, alpha, n_sim=10000, seed=42):
    rng = np.random.default_rng(seed)

    v = np.asarray(violations).astype(int)
    T = len(v)
    p = 1 - alpha

    stat_obs = stat_func(v, alpha)

    stats = []

    for _ in range(n_sim):
        sim = rng.binomial(1, p, size=T)
        stat = stat_func(sim, alpha)
        if np.isfinite(stat):
            stats.append(stat)

    stats = np.array(stats)

    p_value = (np.sum(stats >= stat_obs) + 1) / (len(stats) + 1)

    return {
        "stat_obs": stat_obs,
        "p_value_mc": p_value
    }
    
    
    
def mc_kupiec(violations, alpha, n_sim=10000):
    return monte_carlo_test(
        lambda v, a: kupiec_test(v, a)["LR_pof"],
        violations,
        alpha,
        n_sim
    )


def mc_christoffersen_ind(violations, alpha, n_sim=10000):
    return monte_carlo_test(
        lambda v, a: christoffersen_test(v, a)["LR_ind"],
        violations,
        alpha,
        n_sim
    )


def mc_conditional_coverage(violations, alpha, n_sim=10000):
    return monte_carlo_test(
        lambda v, a: christoffersen_test(v, a)["LR_cc"],
        violations,
        alpha,
        n_sim
    )
    
    
def interval_forecast_test(violations, alpha):
    """
    Equivalent to Christoffersen conditional coverage
    """
    res = christoffersen_test(violations, alpha)

    return {
        "LR_cc": res["LR_cc"],
        "p_value": res["p_value_cc"]
    }
    
    
    
    
