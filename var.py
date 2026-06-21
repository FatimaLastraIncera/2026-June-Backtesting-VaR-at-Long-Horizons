from var_models.gaussian_var import gaussian_var
from var_models.historical_var import historical_var
from var_models.garch_var import garch_var, garch_var_student
from var_models.block_maxima_var import block_maxima_var
from var_models.pot_var import pot_var

import pandas as pd
import numpy as np


VAR_MODELS = {
    'gaussian': gaussian_var,
    'historical': historical_var,
    'garch': garch_var,
    'garch_t': garch_var_student,
    'block_maxima': block_maxima_var,
    'pot': pot_var,
}



class VaR:

    def __init__(
        self,
        data,
        type='gaussian',
        alpha=0.99,
        rolling_window=True,
        overlapping=True,
        params=None
    ) -> None:

        if type not in VAR_MODELS:
            raise ValueError(f"Type of VaR {type} unknown")

        self.data = data
        self.type = type
        self.alpha = alpha

        self.var = None
        self.losses = None
        self.violations = None
        self.dates = None

        self.rolling_window = rolling_window
        self.overlapping = overlapping

        self.params = params if params is not None else {}


    def compute_var(
        self,
        window=1000,
        horizon=1
    ):

        returns = np.asarray(self.data.logreturns)

        n = len(returns)

        if n <= window + horizon:
            raise ValueError(
                "Not enough observations for chosen window/horizon"
            )

        if self.overlapping:
            step = 1
        else:
            step = horizon

        forecast_dates = list(
            range(window, n - horizon + 1, step)
        )

        n_forecasts = len(forecast_dates)

        var = np.empty(n_forecasts)

        losses = np.empty(n_forecasts)

        violations = np.empty(n_forecasts, dtype=int)

        only_one = not self.rolling_window

        if hasattr(self.data, 'dates'):
            dates = self.data.dates[
                [t + horizon - 1 for t in forecast_dates]
            ]
        else:
            dates = np.arange(n_forecasts)

        if only_one:

            train = returns[0:window]

            fixed_var = VAR_MODELS[self.type](
                train,
                alpha=self.alpha,
                horizon=horizon,
                **self.params
            )

            if isinstance(fixed_var, tuple):
                fixed_var = fixed_var[0]

        for i, t in enumerate(forecast_dates):

            train = returns[t-window:t]

            future_returns = returns[t:t+horizon]

            loss_t = -np.sum(future_returns)

            if only_one:

                var_t = fixed_var

            else:

                var_t = VAR_MODELS[self.type](
                    train,
                    alpha=self.alpha,
                    horizon=horizon,
                    **self.params
                )

                if isinstance(var_t, tuple):
                    var_t = var_t[0]
                    
                if np.isnan(var_t):

                    print(
                        f"[WARNING] NaN VaR "
                        f"at t={t} "
                        f"for model={self.type}"
                    )

                    continue

            var[i] = var_t

            losses[i] = loss_t

            violations[i] = int(loss_t > var_t)

        self.var = var
        self.losses = losses
        self.violations = violations
        self.dates = dates

        return {
            'var': self.var,
            'losses': self.losses,
            'violations': self.violations,
            'dates': self.dates
        }