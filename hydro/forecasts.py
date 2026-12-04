"""Inflow forecasts made at the start of a planning window.

Known components (forecast: false in the plant config) always use their actual values.
Forecast components use the chosen method:
    perfect      actual values (perfect foresight)
    persistence  mean of the latest 24 hours of gauge readings, held constant
                 (as in Broman et al. 2026 and Roni et al. 2023)
    nwm          NOAA National Water Model medium-range forecast (member 1) at the component's
                 nwm_feature_id, as published: the newest cycle in hand at decision time, scaled
                 by the component's scale (the same k as the observed series), no bias correction
    nwm-shifted  the same, every hour moved by its gap from the gauge in the latest hour read
                 (never below zero): NWM's forecast change from the level the operator can see

A gauge lag_h hours upstream has already measured the water that arrives in the first lag_h hours
of the window, so those hours use actual values and the forecast starts after them.

A plan that looks further than the forecast, or than what is known of upstream flow, ends on
seasonal means: past its last covered hour a component is the mean for that time of year, the
same whatever the forecast method.

A forecast's error can be scaled: the plan then sees actual + error_scale × (forecast − actual),
which is the forecast itself at 1 and perfect foresight at 0.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from hydro.inputs import forecast_columns
from hydro.settings import EST, PERSISTENCE_H
from hydro.sources import nwm

NWM_FORECASTS = ("nwm", "nwm-shifted")
FORECASTS = ("perfect", "persistence", *NWM_FORECASTS)
CFS_PER_CMS = 35.3147


def inflow_forecast(plant, inputs, t0, hours, forecast, forecast_h=None, known_h=None, seasonal=None, components=None,
                    error_scale=1.0):
    """Total inflow forecast (cfs) for the `hours` hours starting at t0, made with data through t0 − 1 h.

    The forecast covers the first forecast_h of those hours and the known components are known
    for the first known_h (each all of them if None). Past its hours a component is its seasonal
    mean (`seasonal`: one column per component, for the hours of `inputs`). `components` names
    the ones the forecast must predict, the rest being known (those the plant config marks if None).
    error_scale multiplies the method's error in the hours it forecasts, floored at no flow.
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
        read_h = min(lag_h, covered)  # arrivals the gauge had read before t0
        if name not in to_forecast or forecast == "perfect" or read_h == covered:
            total[:covered] += arriving
            continue
        measured = t0 + pd.Timedelta(hours=lag_h)  # arrivals before this hour were read at the gauge before t0
        if forecast == "persistence":
            ahead = inputs.loc[measured - pd.Timedelta(hours=PERSISTENCE_H): measured - pd.Timedelta(hours=1), name].mean()
        else:
            ahead = c["scale"] * nwm_hourly(c["nwm_feature_id"], t0, covered - read_h)
            if forecast == "nwm-shifted":
                gap = inputs.at[measured - pd.Timedelta(hours=1), name] - c["scale"] * nwm_hourly(c["nwm_feature_id"], t0, 1, before_h=1)[0]
                ahead = np.maximum(ahead + gap, 0.0)
        total[:read_h] += arriving[:read_h]
        if error_scale == 1:
            total[read_h:covered] += ahead
        else:
            total[read_h:covered] += np.maximum(arriving[read_h:] + error_scale * (ahead - arriving[read_h:]), 0.0)
    return total


def running_errors(plant, inputs, days, forecast, lead_h, components=None, error_scale=1.0):
    """For each of `days`, the furthest the forecast behind its schedule would carry the pond from
    its plan during the day: the largest size, over the day's hours, of the running sum of forecast
    less actual inflow since the schedule was fixed, lead_h hours before the day (cfs·h)."""
    errors = []
    for day in days:
        t0 = day - pd.Timedelta(hours=lead_h)
        ahead = inflow_forecast(plant, inputs, t0, lead_h + 24, forecast, components=components, error_scale=error_scale)
        actual = inputs.loc[t0: t0 + pd.Timedelta(hours=lead_h + 23), "inflow"].to_numpy()
        errors.append(np.abs(np.cumsum(ahead - actual))[lead_h:].max())
    return pd.Series(errors, index=days)


def nwm_cycle(t0):
    """Latest NWM cycle (naive UTC) whose files are published by decision time t0 (naive EST)."""
    return (_utc(t0) - pd.Timedelta(hours=nwm.LATENCY_H)).floor("6h")


def fetch_nwm(plant, start, end, lead_h):
    """Download what NWM forecasts need for schedules of the days `start` to `end`, each fixed
    lead_h hours before its day (several values of lead_h allowed)."""
    days = pd.date_range(start, end, freq="D")
    cycles = {nwm_cycle(day - pd.Timedelta(hours=h)) for day in days for h in np.atleast_1d(lead_h)}
    nwm.get_nwm([c["nwm_feature_id"] for c in plant["inflow"]["components"] if "nwm_feature_id" in c], sorted(cycles))


def nwm_in_hand(feature_id, t0):
    """The NWM forecast an operator holds at decision time t0 (naive EST): the newest stored cycle
    published by then, which is an older one where the archive lacks the latest.

    Outputs: (cycle time (naive UTC), NWM version, lead hours, streamflow in m³/s at each)
    """
    cycles, versions, q = _reach(feature_id)
    latest = nwm_cycle(t0)
    i = cycles.searchsorted(latest, side="right") - 1
    if i < 0 or latest - cycles[i] > pd.Timedelta(hours=nwm.MAX_AGE_H):
        raise ValueError(f"no stored NWM cycle for reach {feature_id} within {nwm.MAX_AGE_H} h before {latest}")
    has = ~np.isnan(q[i])
    return cycles[i], versions[i], np.flatnonzero(has) + 1, q[i][has]


def nwm_hourly(feature_id, t0, hours, before_h=0):
    """NWM forecast (cfs) for each hour-beginning EST hour of the window starting at t0, or
    before_h hours before it, from the cycle in hand at t0.

    NWM streamflow is instantaneous at each valid time, so an hour's value is the mean of the
    values at its start and end; between a cycle's leads the flow runs in a straight line, and
    past its last lead the last value is held.
    """
    cycle, _, leads, q = nwm_in_hand(feature_id, t0)
    edges = (_utc(t0) - cycle) / pd.Timedelta(hours=1) - before_h + np.arange(hours + 1)
    if edges[0] < leads[0]:
        raise ValueError(f"NWM cycle {cycle} starts after {t0} (EST)")
    v = np.interp(edges, leads, q)
    return CFS_PER_CMS * (v[:-1] + v[1:]) / 2


def day_ahead_share(plant, inputs, days, forecast, lead_h):
    """A forecast's mean flow over each of `days` as a share of the flow that arrived, for a
    schedule fixed lead_h hours before the day: a column per inflow component that is forecast,
    each as the plan saw it with the other components known."""
    names = [c["name"] for c in plant["inflow"]["components"]]
    share = {}
    for name in forecast_columns(plant):
        others = [n for n in names if n != name]
        rows = []
        for day in days:
            arrived = inputs.loc[day: day + pd.Timedelta(hours=23)]
            seen = inflow_forecast(plant, inputs, day - pd.Timedelta(hours=lead_h), lead_h + 24, forecast, components=[name])[lead_h:]
            rows.append((seen.mean() - arrived[others].sum(axis=1).mean()) / arrived[name].mean())
        share[name] = rows
    return pd.DataFrame(share, index=days)


def nwm_versions(plant, times):
    """The NWM version behind the forecast in hand at each of `times` (naive EST)."""
    feature_id = next(c["nwm_feature_id"] for c in plant["inflow"]["components"] if "nwm_feature_id" in c)
    return np.array([nwm_in_hand(feature_id, t)[1] for t in times])


def _utc(t):
    return pd.Timestamp(t).tz_localize(EST).tz_convert("UTC").tz_localize(None)


@lru_cache(maxsize=None)
def _reach(feature_id):
    """One reach's stored cycles that the archive holds: (cycle times, versions, streamflow [cycle, lead − 1])."""
    table = nwm.load_nwm().loc[feature_id].dropna(subset="version")
    return table.index, table["version"].to_numpy(), table.drop(columns="version").to_numpy(float)
