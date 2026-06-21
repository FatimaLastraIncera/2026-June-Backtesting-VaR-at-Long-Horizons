import numpy as np
import yfinance as yf
from scipy.stats import t



# ------------- GET RETURNS -------------

def generate_gaussian_returns(n, mu=0, sigma=0.2, seed=None):
    """Generate gaussian returns for n dates given its mu and sigma yearly"""
    
    mu = mu / 252
    sigma = sigma / np.sqrt(252)
    
    if seed is None:
        return np.random.normal(mu, sigma, size=n)
    else:
        rng = np.random.default_rng(seed)
        return rng.normal(mu, sigma, size=n)



def generate_student_returns(n, mu=0, sigma=0.2, df=5):
    mu = mu / 252
    sigma = sigma / np.sqrt(252)

    z = t.rvs(df, size=n)
    z = z / np.sqrt(df / (df - 2))  # variance = 1

    return mu + sigma * z


def generate_jump_diffusion_returns(n, mu=0, sigma=0.2,
                                    lam=0.05, jump_mean=-0.02, jump_std=0.05):
    mu = mu / 252
    sigma = sigma / np.sqrt(252)

    returns = np.zeros(n)

    for t in range(n):
        normal_part = np.random.normal(mu, sigma)

        # jump
        if np.random.rand() < lam:
            jump = np.random.normal(jump_mean, jump_std)
        else:
            jump = 0.0

        returns[t] = normal_part + jump

    return returns


def generate_garch_normal(n, mu=0, omega=1e-6, alpha=0.05, beta=0.94):
    mu = mu / 252

    r = np.zeros(n)
    eps = np.zeros(n)
    sigma2 = np.zeros(n)

    sigma2[0] = omega / (1 - alpha - beta)

    for t in range(1, n):
        z = np.random.normal()
        eps[t] = np.sqrt(sigma2[t-1]) * z
        r[t] = mu + eps[t]
        sigma2[t] = omega + alpha * eps[t]**2 + beta * sigma2[t-1]

    return r


def generate_garch_student(n, mu=0, omega=1e-6, alpha=0.05, beta=0.94, df=5):
    mu = mu / 252

    r = np.zeros(n)
    eps = np.zeros(n)
    sigma2 = np.zeros(n)

    sigma2[0] = omega / (1 - alpha - beta)

    for t in range(1, n):
        z = np.random.standard_t(df)
        z = z / np.sqrt(df / (df - 2))

        eps[t] = np.sqrt(sigma2[t-1]) * z
        r[t] = mu + eps[t]
        sigma2[t] = omega + alpha * eps[t]**2 + beta * sigma2[t-1]

    return r




    
def get_sp500_returns(start_date, end_date):
    """Gets the SP500 returns and log returns between two dates as pd.DataFrame"""
    values = get_sp500_daily_values(start_date, end_date)
    
    simple_returns = values.pct_change().dropna()
    log_returns = np.log(values / values.shift(1)).dropna()
    
    return simple_returns, log_returns



# ------------- HELPFUL FUNCTIONS -------------


def get_sp500_daily_values(start_date, end_date):
    """Returns the closing values of the SP500 between two given dates"""
    
    
    sp500 = yf.download("^GSPC", start=start_date, end=end_date)
    values = sp500["Close"]
    
    return values


# ------------- DICTIONNARY OF FUNCTIONS -------------

return_generators = {
            'gaussian': generate_gaussian_returns,
            'student': generate_student_returns,
            'garch_normal': generate_garch_normal,
            'garch_stuent': generate_garch_student
        }



if __name__ == "__main__":
    start_date = "2020-01-01"
    end_date = "2024-01-01"
    
    print(np.array(get_sp500_returns(start_date, end_date)[0]['^GSPC']))
    
