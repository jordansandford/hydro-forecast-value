"""Build one plant's hourly model inputs, downloading raw data when it is not stored locally.

Inflow (PLAN.md §3) is a sum of components from the plant config:
    I_t = Σ_c scale_c × gauge_c(t − lag_c)
Components marked forecast: true are the part a forecast must predict; the rest are known.
A component with scale: auto gets the k that makes mean(I) = mean(validation outflow).
For Wilder: I = Wells River (lag 8 h, known) + k × White River (forecast).
"""

import pandas as pd

from hydro.settings import PROCESSED
from hydro.sources import isone, usgs

MAX_GAP_H = 6  # interpolate gauge gaps up to this many hours; longer gaps stay NaN


def build_hourly(plant, start, end):
    """Assemble the hourly input table for one plant over [start, end].

    Fit auto scales over a long period (e.g. the full record), not a single week.

    Outputs: DataFrame on a naive fixed-EST hourly index with columns
        lmp_da          day-ahead LMP at the plant node ($/MWh)
        <component>     one column per inflow component, scaled and lagged (cfs)
        inflow          sum of components (cfs)
        outflow_obs     observed outflow from the validation gauges (cfs), if configured
        approved        True if every gauge value used in the row is USGS-approved
    df.attrs["scales"] holds the scale used for each component (fitted ones included).
    """
    comps = plant["inflow"]["components"]
    validation = plant["inflow"].get("validation", {}).get("outflow", [])
    sites = {c["site"] for c in comps} | {v["site"] for v in validation}
    gauges = {s: load_gauge(s, start, end) for s in sites}

    df = pd.DataFrame({"lmp_da": isone.get_lmp(plant["price"]["node_id"], start, end)})
    approved = pd.Series(True, index=df.index)
    unscaled = {}
    for c in comps:
        g = gauges[c["site"]]
        unscaled[c["name"]] = g["cfs"].shift(c["lag_h"]).reindex(df.index)
        approved &= g["approved"].shift(c["lag_h"], fill_value=False).reindex(df.index, fill_value=False)

    if validation:
        df["outflow_obs"] = sum(v["scale"] * gauges[v["site"]]["cfs"].reindex(df.index) for v in validation)
        for v in validation:
            approved &= gauges[v["site"]]["approved"].reindex(df.index, fill_value=False)

    scales = fit_scales(comps, unscaled, df.get("outflow_obs"))
    for c in comps:
        df[c["name"]] = scales[c["name"]] * unscaled[c["name"]]
    df["inflow"] = df[[c["name"] for c in comps]].sum(axis=1, min_count=len(comps))
    df["approved"] = approved

    cols = ["lmp_da", *[c["name"] for c in comps], "inflow"] + (["outflow_obs"] if validation else []) + ["approved"]
    df = df.loc[str(start):str(end), cols]
    df.index.name = "t"
    df.attrs["scales"] = scales
    return df


def fit_scales(comps, unscaled, outflow):
    """Scale per component; at most one "auto", fitted so mean(Σ components) = mean(outflow)
    over the hours where everything is present."""
    scales = {c["name"]: c["scale"] for c in comps}
    auto = [n for n, s in scales.items() if s == "auto"]
    if not auto:
        return {n: float(s) for n, s in scales.items()}
    if len(auto) > 1 or outflow is None:
        raise ValueError("scale: auto needs exactly one auto component and a validation outflow")
    k_name = auto[0]
    ok = outflow.notna()
    for s in unscaled.values():
        ok &= s.notna()
    known = sum(float(scales[n]) * s[ok] for n, s in unscaled.items() if n != k_name)
    scales[k_name] = float((outflow[ok] - known).mean() / unscaled[k_name][ok].mean())
    return {n: float(s) for n, s in scales.items()}


def forecast_columns(plant):
    """Names of the inflow components that a forecast must predict."""
    return [c["name"] for c in plant["inflow"]["components"] if c["forecast"]]


def load_gauge(site, start, end):
    """Hourly gauge table (cfs, approved) with short gaps interpolated; downloads if needed."""
    h = usgs.to_hourly(usgs.get_flow(site, start, end))
    h["cfs"] = h["cfs"].interpolate(limit=MAX_GAP_H, limit_area="inside")
    return h


def save_hourly(df, plant, out_dir=PROCESSED):
    """Write the hourly table to data/processed/<plant>_hourly.csv; returns the path."""
    path = out_dir / f"{plant['name']}_hourly.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return path


def check_balance(df, plant):
    """Daily water balance of the inflow decomposition against observed outflow.

    If the inflow is right, daily mean (inflow − outflow) is the pond's storage change
    divided by 24 h. It should be small and fit within the storage band.

    Outputs: DataFrame per complete day with inflow, outflow_obs, resid (cfs, daily mean),
             within_band (|resid| × 24 h ≤ band volume), and approved (all hours approved).
    """
    cols = df[["inflow", "outflow_obs"]]
    complete = cols.notna().all(axis=1).resample("D").sum() == 24
    daily = cols.resample("D").mean()[complete]
    daily["resid"] = daily["inflow"] - daily["outflow_obs"]
    daily["within_band"] = daily["resid"].abs() * 24 <= plant["model"]["v_max"]
    daily["approved"] = df["approved"].resample("D").min().astype(bool)[complete]
    return daily


def lag_scan(gauge_cfs, outflow, lags=range(0, 25)):
    """Correlation between the hourly fluctuations of an upstream gauge (shifted by each lag)
    and of the outflow. Fluctuation = value minus its centred 24-h mean, which removes the
    seasonal level so the peak picks up the travel time of daily release cycles.

    Outputs: Series of correlation by lag (hours).
    """
    def wiggle(s):
        return s - s.rolling(24, center=True, min_periods=18).mean()

    g, o = wiggle(gauge_cfs), wiggle(outflow)
    return pd.Series({lag: g.shift(lag).corr(o) for lag in lags}, name="corr")
