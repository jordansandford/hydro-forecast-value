"""Build one plant's hourly model inputs, downloading raw data when it is not stored locally.

Inflow is a sum of components from the plant config:
    I_t = Σ_c scale_c × gauge_c(t − lag_c)
Components marked forecast: true are the part a forecast must predict; the rest are known.
A component listed under another's `less` is taken out of it: both gauges measure that water.
For Wilder: I = (Wells River − 1.3 × Passumpsic), known, + 1.3 × Passumpsic + k × White River, forecast.

A plant loaded with a storm scale other than 1 has a river whose storms are larger or smaller than
those observed (scale_storms). Storms are always found, and a day of storage measured, on the
observed river.
"""

import numpy as np
import pandas as pd

from hydro.settings import (MAX_GAP_H, REFERENCE_PERIOD, SEASONAL_SMOOTHING_DAYS, SPRING_MONTHS, STORM_DAYS_AFTER,
                            STORM_DAYS_BEFORE, STORM_RISE_QUANTILE)
from hydro.sources import isone, usgs


def build_inputs(plant, start, end):
    """Hourly input table for one plant over [start, end], as observed_inputs describes it: the
    observed river, or one with its storms scaled if the plant was loaded so."""
    observed = observed_inputs(plant, start, end)
    scales = plant["model"]["storm_scale"], plant["model"]["spring_storm_scale"]
    return observed if scales == (1, 1) else scale_storms(plant, observed, *scales)


def observed_inputs(plant, start, end):
    """Hourly input table for one plant over [start, end], on a naive fixed-EST index.

    Columns:
        lmp_da, lmp_rt  day-ahead and real-time price ($/MWh); lmp_rt is empty before
                        isone.FIRST_DAY["rt"]
        <component>     one per inflow component: scaled, lagged and net of the components taken
                        out of it (cfs)
        inflow          their sum (cfs)
        outflow_obs     from the validation gauges, if configured (cfs)
        approved        True if every gauge value used in the row is USGS-approved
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


def scale_storms(plant, observed, storm_scale, spring_storm_scale):
    """`observed` inputs with the storms of the forecast components scaled.

    In each storm window a component's storm part is its flow above the straight line joining its
    flow at the window's first and last hours. That part is multiplied by spring_storm_scale in a
    window whose natural inflow is highest in SPRING_MONTHS and by storm_scale in any other.
    Outside the windows, and for the known components, the river is as observed. A window cut by
    an end of `observed` is scaled over the part that is there.
    """
    names = [c["name"] for c in plant["inflow"]["components"]]
    scaled = observed.copy()
    for window in storm_windows(plant, observed)[0].itertuples():
        scale = spring_storm_scale if window.peak_day.month in SPRING_MONTHS else storm_scale
        hours = slice(window.first_day, window.first_day + pd.Timedelta(days=window.days) - pd.Timedelta(hours=1))
        for name in forecast_columns(plant):
            flow = observed.loc[hours, name].dropna()
            if len(flow) > 1:
                line = np.interp(flow.index.asi8, flow.index.asi8[[0, -1]], flow.to_numpy()[[0, -1]])
                scaled.loc[flow.index, name] = flow + (scale - 1) * (flow - line).clip(lower=0)
    scaled["inflow"] = scaled[names].sum(axis=1, min_count=len(names))
    return scaled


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


def storm_cutoff(plant):
    """The rise of natural inflow that makes a storm (cfs): the STORM_RISE_QUANTILE of natural_rise
    over the hours of REFERENCE_PERIOD, whatever period a run covers."""
    first, last = REFERENCE_PERIOD
    day = pd.Timedelta(days=1)
    record = observed_inputs(plant, (pd.Timestamp(first) - day).date(), (pd.Timestamp(last) + day).date())  # a day either side, for the end rises
    return natural_rise(plant, record).loc[first:last].quantile(STORM_RISE_QUANTILE)


def storms(plant, inputs):
    """One row per storm of `inputs`, judged on natural inflow alone: a run of hours whose
    natural_rise is above storm_cutoff. steepest is its hour of largest rise, rise_cfs that rise,
    and peak the hour natural inflow then peaks."""
    natural, rise = inputs[forecast_columns(plant)].sum(axis=1), natural_rise(plant, inputs)
    above = rise > storm_cutoff(plant)
    rows = []
    for _, run in rise[above].groupby((above != above.shift(fill_value=False)).cumsum()[above]):
        steepest = run.idxmax()
        peak = natural.loc[steepest: run.index[-1] + pd.Timedelta(days=1)].idxmax()  # a rise looks 24 hours ahead of its hour
        rows.append({"steepest": steepest, "rise_cfs": run.max(), "peak": peak})
    return pd.DataFrame(rows, columns=["steepest", "rise_cfs", "peak"])


def storm_days(plant, inputs):
    """True for each day of `inputs` in a storm window: from STORM_DAYS_BEFORE days before the day
    of a storm's steepest hour, when foresight can still make room, to STORM_DAYS_AFTER days after
    the day of its peak."""
    day = pd.Timedelta(days=1)
    in_window = pd.Series(False, index=pd.date_range(inputs.index[0].normalize(), inputs.index[-1].normalize(), freq="D"))
    for storm in storms(plant, inputs).itertuples():
        in_window.loc[storm.steepest.normalize() - STORM_DAYS_BEFORE * day: storm.peak.normalize() + STORM_DAYS_AFTER * day] = True
    return in_window


def storm_windows(plant, inputs):
    """The storm windows of `inputs`, each a run of consecutive storm-window days, numbered from 1.

    Outputs: (table, window). table has one row per window:
                 first_day, days   its first day and its length
                 storms, rise_cfs  the storms it holds and the largest rise among them
                 peak_day          its day of highest natural inflow
                 peak_cfs          its highest total inflow
                 above_capacity    the share of its hours with total inflow above turbine capacity
             window is the window each day of `inputs` is in, 0 for a day in none
    """
    in_window = storm_days(plant, inputs)
    window = (in_window & ~in_window.shift(fill_value=False)).cumsum().where(in_window, 0)
    found = storms(plant, inputs)
    of_storm = found.groupby(window[found["steepest"].dt.normalize()].to_numpy())["rise_cfs"]
    of_hour = pd.Series(window[inputs.index.normalize()].to_numpy(), index=inputs.index)
    inflow = inputs["inflow"].groupby(of_hour)
    natural = inputs[forecast_columns(plant)].sum(axis=1).resample("D").mean()
    table = pd.DataFrame({
        "first_day": pd.Series(window.index, index=window).groupby(level=0).first(),
        "days": window.groupby(window).size(),
        "storms": of_storm.size(),
        "rise_cfs": of_storm.max(),
        "peak_day": natural.groupby(window).idxmax(),
        "peak_cfs": inflow.max(),
        "above_capacity": (inputs["inflow"] > plant["model"]["q_max"]).groupby(of_hour).mean(),
    }).drop(index=0, errors="ignore").astype({"storms": int})
    table.index.name = "window"
    return table, window


def lone_storm_peaks(plant, inputs):
    """The day natural inflow peaks in each storm of `inputs` that is alone in its window."""
    windows, window = storm_windows(plant, inputs)
    found = storms(plant, inputs)
    alone = windows.loc[window[found["steepest"].dt.normalize()].to_numpy(), "storms"].to_numpy() == 1
    return pd.DatetimeIndex(found.loc[alone, "peak"].dt.normalize())


def day_kinds(plant, inputs):
    """Each day of `inputs` as "overflow storms" (a storm window with inflow above turbine capacity
    in some hour), "storms below capacity" (any other storm window) or "other days"."""
    windows, window = storm_windows(plant, inputs)
    overflow = windows["peak_cfs"] > plant["model"]["q_max"]
    return window.map(overflow.map({True: "overflow storms", False: "storms below capacity"})).fillna("other days")


def mean_inflow(plant):
    """Mean inflow (cfs) over REFERENCE_PERIOD. A day of storage is 24 hours of it, whatever
    period a run covers."""
    return observed_inputs(plant, *REFERENCE_PERIOD)["inflow"].mean()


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
