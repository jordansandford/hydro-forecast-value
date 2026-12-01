"""Build one plant's hourly model inputs, downloading raw data when it is not stored locally.

Inflow is a sum of components from the plant config:
    I_t = Σ_c scale_c × gauge_c(t − lag_c)
Components marked forecast: true are the part a forecast must predict; the rest are known.
For Wilder: I = Wells River (lag 8 h, known) + k × White River (forecast).
"""

import pandas as pd

from hydro.sources import isone, usgs

MAX_GAP_H = 12  # gauge gaps up to this long are interpolated (USGS estimates for iced periods
                # come up to 12 h apart); longer gaps stay NaN


def build_inputs(plant, start, end):
    """Hourly input table for one plant over [start, end], on a naive fixed-EST index.

    Columns: lmp_da ($/MWh); one per inflow component, scaled and lagged (cfs); inflow, their sum;
    outflow_obs from the validation gauges, if configured; approved, True if every gauge value
    used in the row is USGS-approved.
    """
    comps = plant["inflow"]["components"]
    validation = plant["inflow"].get("validation", {}).get("outflow", [])
    sites = {c["site"] for c in comps} | {v["site"] for v in validation}
    gauges = {s: load_gauge(s, start, end) for s in sites}

    df = pd.DataFrame({"lmp_da": isone.get_lmp(plant["price"]["node_id"], start, end)})
    approved = pd.Series(True, index=df.index)
    for c in comps:
        g = gauges[c["site"]]
        df[c["name"]] = c["scale"] * g["cfs"].shift(c["lag_h"]).reindex(df.index)
        approved &= g["approved"].shift(c["lag_h"], fill_value=False).reindex(df.index, fill_value=False)

    if validation:
        df["outflow_obs"] = sum(v["scale"] * gauges[v["site"]]["cfs"].reindex(df.index) for v in validation)
        for v in validation:
            approved &= gauges[v["site"]]["approved"].reindex(df.index, fill_value=False)

    df["inflow"] = df[[c["name"] for c in comps]].sum(axis=1, min_count=len(comps))
    df["approved"] = approved

    cols = ["lmp_da", *[c["name"] for c in comps], "inflow"] + (["outflow_obs"] if validation else []) + ["approved"]
    df = df.loc[str(start):str(end), cols]
    df.index.name = "t"
    return df


def forecast_columns(plant):
    """Names of the inflow components that a forecast must predict."""
    return [c["name"] for c in plant["inflow"]["components"] if c["forecast"]]


def load_gauge(site, start, end):
    """Hourly gauge table (cfs, approved) with short gaps interpolated; downloads if needed."""
    h = usgs.to_hourly(usgs.get_flow(site, start, end))
    gap = h["cfs"].isna()
    gap_h = gap.groupby((~gap).cumsum()).transform("sum")  # length of the gap each hour is in
    h["cfs"] = h["cfs"].interpolate(limit_area="inside").mask(gap & (gap_h > MAX_GAP_H))
    return h
