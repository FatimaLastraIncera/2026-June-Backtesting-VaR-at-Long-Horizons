import numpy as np

def simulate_garch_paths(model_fit, horizon, n_sim):
    sim = model_fit.forecast(horizon=horizon, method='simulation', simulations=n_sim)
    paths = sim.simulations.values  # shape: (horizon, n_sim)
    return paths.T  # shape: (n_sim, horizon)