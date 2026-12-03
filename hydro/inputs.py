"""Build one plant's hourly model inputs, downloading raw data when it is not stored locally.

Inflow is a sum of components from the plant config:
    I_t = Σ_c scale_c × gauge_c(t − lag_c)
Components marked forecast: true are the part a forecast must predict; the rest are known.
A component listed under another's `less` is taken out of it: both gauges measure that water.
For Wilder: I = (Wells River − 1.3 × Passumpsic), known, + 1.3 × Passumpsic + k × White River, forecast.
"""

import numpy as np
import pandas as pd

from hydro.settings import (MAX_GAP_H, REFERENCE_PERIOD, SEASONAL_SMOOTHING_DAYS, STORM_DAYS_AFTER, STORM_DAYS_BEFORE,
                            STORM_RISE_QUANTILE)
from hydro.sources import isone, usgs


def build_inputs(plant, start, end):
    """Hourly input table for one plant over [start, end], on a naive fixed-EST index.

    Columns: lmp_da and lmp_rt, the day-ahead and real-time price ($/MWh; lmp_rt is empty before
    isone.FIRST_DAY["rt"]); one per inflow component, scaled, lagged and net of the components
    taken out of it (cfs); inflow, their sum;
    outflow_obs from the validation gauges, if configured; approved, True if every gauge value
    used in the row is USGS-approved.
    """
    comps = plant["inflow"]["components"]
    validation = plant["inflow"].get("validation", {}).get("outflow", [])
    sites = {c["site"] for c in comps} | {v["site"] for v in validation}
    gauges = {s: load_gauge(s, start, end) for s in sites}

    node = plant["price"]["node_id"]
    df = pd.DataFrame({"lmp_da": isone.get_lmp(node, start, end)})
    # Real-time prices settle a run; only day-ahead prices are needed for μ's year of history before it.
    rt_start = max(pd.Timestamp(start), pd.Timestamp(isone.FIRST_DAY["rt"]))
    if rt_start <= pd.Timestamp(end):
        df["lmp_rt"] = isone.get_lmp(node, rt_start, end, market="rt").reindex(df.index)
    else:
        df["lmp_rt"] = float("nan")
    approved = pd.Series(True, index=df.index)
    for c in comps:
        g = gauges[c["site"]]
        df[c["name"]] = c["scale"] * g["cfs"].shift(c["lag_h"]).reindex(df.index)
        approved &= g["approved"].shift(c["lag_h"], fill_value=False).reindex(df.index, fill_value=False)
    for c in comps:
        for name in c.get("less", []):
            df[name] = df[name].fillna(0.0)  # in a gap of its own gauge the water stays where it was measured
            df[c["name"]] -= df[name]

    if validation:
        df["outflow_obs"] = sum(v["scale"] * gauges[v["site"]]["cfs"].reindex(df.index) for v in validation)
        for v in validation:
            approved &= gauges[v["site"]]["approved"].reindex(df.index, fill_value=False)

    df["inflow"] = df[[c["name"] for c in comps]].sum(axis=1, min_count=len(comps))
    df["approved"] = approved

    cols = ["lmp_da", "lmp_rt", *[c["name"] for c in comps], "inflow"] + (["outflow_obs"] if validation else []) + ["approved"]
    df = df.loc[str(start):str(end), cols]
    df.index.name = "t"
    return df


def forecast_columns(plant):
    """Names of the inflow components that a forecast must predict."""
    return [c["name"] for c in plant["inflow"]["components"] if c["forecast"]]


def water_year(index):
    """October to September, named for the year it ends in."""
    return index.year + (index.month >= 10)


def natural_rise(plant, inputs):
    """For each hour, the mean of the forecast components over the 24 hours from it less their
    mean over the 24 hours before it (cfs)."""
    mean_24h = inputs[forecast_columns(plant)].sum(axis=1).rolling(24).mean()  # over the 24 hours ending with each hour
    return mean_24h.shift(-23) - mean_24h.shift(1)


def storm_days(plant, inputs):
    """True for each day of `inputs` in a storm window, judged on natural inflow alone.

    A storm is a run of hours whose natural_rise is above the STORM_RISE_QUANTILE of that rise over
    the hours of REFERENCE_PERIOD. Its window runs from STORM_DAYS_BEFORE days before the day of
    its steepest hour, when foresight can still make room, to STORM_DAYS_AFTER days after the day
    natural inflow then peaks.
    """
    first, last = REFERENCE_PERIOD
    day = pd.Timedelta(days=1)
    record = build_inputs(plant, (pd.Timestamp(first) - day).date(), (pd.Timestamp(last) + day).date())  # a day either side, for the end rises
    natural, rise = inputs[forecast_columns(plant)].sum(axis=1), natural_rise(plant, inputs)
    above = rise > natural_rise(plant, record).loc[first:last].quantile(STORM_RISE_QUANTILE)
    in_window = pd.Series(False, index=pd.date_range(inputs.index[0].normalize(), inputs.index[-1].normalize(), freq="D"))
    for _, storm in rise[above].groupby((above != above.shift(fill_value=False)).cumsum()[above]):
        steepest = storm.idxmax()
        peak = natural.loc[steepest: storm.index[-1] + day].idxmax()  # a rise looks 24 hours ahead of its hour
        in_window.loc[steepest.normalize() - STORM_DAYS_BEFORE * day: peak.normalize() + STORM_DAYS_AFTER * day] = True
    return in_window


def day_kinds(plant, inputs):
    """Each day of `inputs` as "overflow storms" (a storm window with inflow above turbine capacity
    in some hour), "storms below capacity" (any other storm window) or "other days". A window is a
    run of consecutive storm-window days.
    """
    storm = storm_days(plant, inputs)
    window = (storm != storm.shift(fill_value=False)).cumsum()[storm]
    peak_cfs = inputs["inflow"].resample("D").max()[storm]
    overflow = peak_cfs.groupby(window).transform("max") > plant["model"]["q_max"]
    kinds = pd.Series("other days", index=storm.index)
    kinds[storm] = overflow.map({True: "overflow storms", False: "storms below capacity"})
    return kinds


def mean_inflow(plant):
    """Mean inflow (cfs) over REFERENCE_PERIOD. A day of storage is 24 hours of it, whatever
    period a run covers."""
    return build_inputs(plant, *REFERENCE_PERIOD)["inflow"].mean()


def seasonal_inflow(plant, index):
    """Each inflow component's seasonal mean (cfs) at the times of `index`, from REFERENCE_PERIOD:
    what a plan can assume of a day too far ahead to forecast."""
    names = [c["name"] for c in plant["inflow"]["components"]]
    return seasonal_mean(build_inputs(plant, *REFERENCE_PERIOD)[names].resample("D").mean(), index)


def seasonal_mean(daily, index):
    """For each time of `index`, the mean of the days of `daily` within SEASONAL_SMOOTHING_DAYS
    of the same day of the year, in every water year but the time's own."""
    w = SEASONAL_SMOOTHING_DAYS
    days_of_year = range(1, 367)

    def around(by_day):  # sum over the days within w of each day of the year, wrapping at the year's end
        return pd.concat([by_day.iloc[-w:], by_day, by_day.iloc[:w]]).rolling(2 * w + 1, center=True).sum().iloc[w:-w]

    out = pd.DataFrame(index=index, columns=daily.columns, dtype=float)
    own_year = water_year(index)
    for year in np.unique(own_year):
        others = daily[water_year(daily.index) != year]
        total = others.groupby(others.index.day_of_year).sum().reindex(days_of_year, fill_value=0.0)
        count = others.notna().groupby(others.index.day_of_year).sum().reindex(days_of_year, fill_value=0)
        mean = around(total) / around(count)
        out.loc[own_year == year] = mean.loc[index.day_of_year[own_year == year]].to_numpy()
    return out


def load_gauge(site, start, end):
    """Hourly gauge table (cfs, approved) with short gaps interpolated; downloads if needed."""
    h = usgs.to_hourly(usgs.get_flow(site, start, end))
    gap = h["cfs"].isna()
    gap_h = gap.groupby((~gap).cumsum()).transform("sum")  # length of the gap each hour is in
    h["cfs"] = h["cfs"].interpolate(limit_area="inside").mask(gap & (gap_h > MAX_GAP_H))
    return h
