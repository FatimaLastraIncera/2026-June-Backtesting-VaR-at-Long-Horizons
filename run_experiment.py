import os
import pandas as pd
import numpy as np

from data.data import RealData

from var_models.var import VaR

from backtesting.statistical_tests import (
    kupiec_test,
    christoffersen_test,
    mc_kupiec,
    mc_conditional_coverage
)


# test with real data from sp500


MODELS = [
    #'gaussian',
    #'historical',
    #'garch',
    'garch_t',
    #'pot'
]

ALPHAS = [
    #0.99,
    0.995,
    #0.999
]

HORIZONS = [
    #1,
    20,
    #252
]

WINDOW = 1000

OVERLAPPING = False


os.makedirs("results", exist_ok=True)

os.makedirs(
    "results/detailed",
    exist_ok=True
)



data = RealData(
    start_date="1990-01-01",
    end_date="2026-01-01"
)




results = []

for model_name in MODELS:

    print(f"\n========== {model_name} ==========")

    for alpha in ALPHAS:

        for horizon in HORIZONS:

            print(f"alpha={alpha} | horizon={horizon}")

            try:

                var_model = VaR(
                    data=data,
                    type=model_name,
                    alpha=alpha,
                    rolling_window=True,
                    overlapping=OVERLAPPING
                )

                var_model.compute_var(
                    window=WINDOW,
                    horizon=horizon
                )

                violations = var_model.violations

                kupiec = kupiec_test(
                    violations,
                    alpha
                )

                christ = christoffersen_test(
                    violations,
                    alpha
                )

                mc_kup = mc_kupiec(
                    violations,
                    alpha
                )

                mc_cc = mc_conditional_coverage(
                    violations,
                    alpha
                )


                results.append({

                    'model': model_name,

                    'alpha': alpha,

                    'horizon': horizon,

                    'overlapping': OVERLAPPING,

                    'n_obs': len(violations),

                    'n_violations': int(
                        violations.sum()
                    ),

                    'violation_rate':
                        violations.mean(),

                    'kupiec_p':
                        kupiec['p_value'],

                    'christoffersen_p':
                        christ['p_value_cc'],

                    'mc_kupiec_p':
                        mc_kup['p_value_mc'],

                    'mc_cc_p':
                        mc_cc['p_value_mc']
                })

                # DETAILED RESULTS

                detailed_df = pd.DataFrame({

                    'date':
                        var_model.dates,

                    'var':
                        var_model.var,

                    'loss':
                        var_model.losses,

                    'violation':
                        var_model.violations
                })


                detailed_filename = (
                    f"results/detailed/"
                    f"{model_name}"
                    f"_alpha_{alpha}"
                    f"_horizon_{horizon}"
                    f"_overlap_{OVERLAPPING}.csv"
                )

                detailed_df.to_csv(
                    detailed_filename,
                    index=False
                )

                print(
                    f"Saved detailed results -> "
                    f"{detailed_filename}"
                )

            except Exception as e:

                print(f"FAILED: {e}")



df_results = pd.DataFrame(results)

print(df_results)

df_results.to_csv(
    "results/results_overlap_temp.csv",
    index=False
)

print(
    "\nSaved global results -> "
    "results/results_overlap_temp.csv"
)