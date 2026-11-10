"""Inflow forecasts made at the start of a planning window.

Known components (forecast: false in the plant config) always use their actual values.
Forecast components use the chosen method:
    perfect      actual values (perfect foresight)
    persistence  mean of the 24 hours before the window, held constant
                 (as in Broman et al. 2026 and Roni et al. 2023)
"""

import numpy as np
import pandas as pd

from hydro.inputs import forecast_columns

METHODS = ("perfect", "persistence")
PERSISTENCE_H = 24  # persistence averages this many hours before the forecast is made


def inflow_forecast(plant, df, t0, hours, method):
    """Total inflow forecast (cfs) for the `hours` hours starting at t0, made with data through t0 − 1 h.

    Inputs: df from hydro.inputs.build_hourly; t0 a timestamp on its index
    Outputs: array of length `hours`
    """
    if method not in METHODS:
        raise ValueError(f"unknown forecast method {method!r}; use one of {METHODS}")
    window = df.loc[t0: t0 + pd.Timedelta(hours=hours - 1)]
    if len(window) != hours:
        raise ValueError(f"not enough data for a {hours}-h window starting {t0}")

    fc_cols = forecast_columns(plant)
    total = np.zeros(hours)
    for c in plant["inflow"]["components"]:
        name = c["name"]
        if name in fc_cols and method == "persistence":
            total += df.loc[t0 - pd.Timedelta(hours=PERSISTENCE_H): t0 - pd.Timedelta(hours=1), name].mean()
        else:  # known component, or perfect foresight
            total += window[name].to_numpy()
    return total
