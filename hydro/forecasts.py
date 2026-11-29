"""Inflow forecasts made at the start of a planning window.

Known components (forecast: false in the plant config) always use their actual values.
Forecast components use the chosen method:
    perfect      actual values (perfect foresight)
    persistence  mean of the 24 hours before the window, held constant
                 (as in Broman et al. 2026 and Roni et al. 2023)
    nwm          NOAA National Water Model medium-range forecast (member 1) at the component's
                 nwm_feature_id, from the latest cycle available at decision time, scaled by the
                 component's scale (the same k as the observed series). Raw: no bias correction.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from hydro.inputs import forecast_columns
from hydro.settings import EST
from hydro.sources import nwm

METHODS = ("perfect", "persistence", "nwm")
PERSISTENCE_H = 24  # persistence averages this many hours before the forecast is made
CFS_PER_CMS = 35.3147


def inflow_forecast(plant, df, t0, hours, method):
    """Total inflow forecast (cfs) for the `hours` hours starting at t0, made with data through t0 − 1 h.

    Inputs: df from hydro.inputs.build_hourly (its attrs["scales"] give each component's scale);
            t0 a timestamp on its index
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
        elif name in fc_cols and method == "nwm":
            total += df.attrs["scales"][name] * nwm_hourly(c["nwm_feature_id"], t0, hours)
        else:  # known component, or perfect foresight
            total += window[name].to_numpy()
    return total


def nwm_cycle(t0):
    """Latest NWM cycle (naive UTC) whose files are available at decision time t0 (naive EST)."""
    t_utc = pd.Timestamp(t0).tz_localize(EST).tz_convert("UTC").tz_localize(None)
    return (t_utc - pd.Timedelta(hours=nwm.LATENCY_H)).floor("6h")


def nwm_hourly(feature_id, t0, hours):
    """NWM forecast (cfs) for each hour-beginning EST hour of the window starting at t0.

    NWM streamflow is instantaneous at each valid time, so an hour's value is the mean of the
    values at its start and end.
    """
    cycle = nwm_cycle(t0)
    q = _cycle_series(feature_id, cycle)  # m³/s, indexed by valid time (naive EST)
    edges = pd.date_range(t0, periods=hours + 1, freq="h")
    missing = edges.difference(q.index)
    if len(missing):
        raise ValueError(f"NWM cycle {cycle} does not cover {missing[0]} (EST); window too long for its leads")
    v = q.loc[edges].to_numpy()
    if np.isnan(v).any():
        raise ValueError(f"NWM cycle {cycle} has missing values in the window starting {t0}")
    return CFS_PER_CMS * (v[:-1] + v[1:]) / 2


@lru_cache(maxsize=None)
def _cycle_series(feature_id, cycle):
    d = nwm.get_nwm(feature_id, [cycle])
    if d.empty:
        raise ValueError(f"NWM cycle {cycle} unavailable for feature {feature_id}")
    valid_est = d["valid_utc"].dt.tz_localize("UTC").dt.tz_convert(EST).dt.tz_localize(None)
    return pd.Series(d["q_cms"].to_numpy(), index=pd.DatetimeIndex(valid_est))
