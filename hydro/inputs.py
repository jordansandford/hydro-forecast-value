"""Build one plant's hourly model inputs, downloading raw data when it is not stored locally.

Inflow is a sum of components from the plant config:
    I_t = Σ_c scale_c × gauge_c(t − lag_c)
Components marked forecast: true are the part a forecast must predict; the rest are known.
A component with scale: auto gets the k that makes mean(I) = mean(validation outflow).
For Wilder: I = Wells River (lag 8 h, known) + k × White River (forecast).
"""

import pandas as pd

from hydro.sources import isone, usgs

MAX_GAP_H = 6  # interpolate gauge gaps up to this many hours; longer gaps stay NaN


def build_inputs(plant, start, end):
    """Hourly input table for one plant over [start, end], on a naive fixed-EST index.

    Columns: lmp_da ($/MWh); one per inflow component, scaled and lagged (cfs); inflow, their sum;
    outflow_obs from the validation gauges, if configured; approved, True if every gauge value
    used in the row is USGS-approved. attrs["scales"] holds each component's scale.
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
