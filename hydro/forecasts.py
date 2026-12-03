"""Inflow forecasts made at the start of a planning window.

Known components (forecast: false in the plant config) always use their actual values.
Forecast components use the chosen method:
    perfect      actual values (perfect foresight)
    persistence  mean of the latest 24 hours of gauge readings, held constant
                 (as in Broman et al. 2026 and Roni et al. 2023)
    nwm          NOAA National Water Model medium-range forecast (member 1) at the component's
                 nwm_feature_id, from the latest cycle available at decision time, scaled by the
                 component's scale (the same k as the observed series). Raw: no bias correction.

A gauge lag_h hours upstream has already measured the water that arrives in the first lag_h hours
of the window, so those hours use actual values and the forecast starts after them.

A plan that looks further than the forecast, or than what is known of upstream flow, ends on
seasonal means: past its last covered hour a component is the mean for that time of year, the
same whatever the forecast method.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from hydro.inputs import forecast_columns
from hydro.settings import EST, PERSISTENCE_H
from hydro.sources import nwm

FORECASTS = ("perfect", "persistence", "nwm")
CFS_PER_CMS = 35.3147


def inflow_forecast(plant, inputs, t0, hours, forecast, forecast_h=None, known_h=None, seasonal=None, components=None):
    """Total inflow forecast (cfs) for the `hours` hours starting at t0, made with data through t0 − 1 h.

    The forecast covers the first forecast_h of those hours and the known components are known
    for the first known_h (each all of them if None). Past its hours a component is its seasonal
    mean (`seasonal`: one column per component, for the hours of `inputs`). `components` names
    the ones the forecast must predict, the rest being known (those the plant config marks if None).
    """
    if forecast not in FORECASTS:
        raise ValueError(f"unknown forecast {forecast!r}; use one of {FORECASTS}")
    window = inputs.loc[t0: t0 + pd.Timedelta(hours=hours - 1)]
    if len(window) != hours:
        raise ValueError(f"not enough data for a {hours}-h window starting {t0}")

    to_forecast = forecast_columns(plant) if components is None else components
    total = np.zeros(hours)
    for c in plant["inflow"]["components"]:
        name, lag_h = c["name"], c["lag_h"]
        limit_h = forecast_h if name in to_forecast else known_h
        covered = hours if limit_h is None else min(limit_h, hours)
        if covered < hours:
            total[covered:] += seasonal[name].loc[window.index[covered:]].to_numpy()
        arriving = window[name].to_numpy()[:covered]
        if name not in to_forecast or forecast == "perfect":
            total[:covered] += arriving
            continue
        measured = t0 + pd.Timedelta(hours=lag_h)  # arrivals before this hour were read at the gauge before t0
        if forecast == "persistence":
            ahead = inputs.loc[measured - pd.Timedelta(hours=PERSISTENCE_H): measured - pd.Timedelta(hours=1), name].mean()
        else:
            ahead = c["scale"] * nwm_hourly(c["nwm_feature_id"], t0, covered - lag_h)
        total[:lag_h] += arriving[:lag_h]
        total[lag_h:covered] += ahead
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
