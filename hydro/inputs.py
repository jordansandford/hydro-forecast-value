"""Build one plant's hourly model inputs from raw data, and check the inflow decomposition.

Inflow (see PLAN.md §3):
    I_t = R_t + N_t
    R_t = regulated gauge, shifted by lag_h     known in every forecast case
    N_t = k × natural proxy gauge               the only forecast component
    k   = mean(outflow − R) / mean(proxy)       so long-run volume balances
"""

from pathlib import Path

import pandas as pd

from hydro.sources import isone, usgs

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
MAX_GAP_H = 6  # interpolate gauge gaps up to this many hours; longer gaps stay NaN


def build_hourly(plant, raw_dir=RAW):
    """Assemble the hourly input table for one plant.

    Outputs: DataFrame on a naive fixed-EST hourly index with columns
        lmp_da        day-ahead LMP at the plant node ($/MWh)
        regulated     R_t: regulated gauge shifted by its lag (cfs)
        proxy         natural proxy gauge, unscaled (cfs)
        natural       N_t = k × proxy (cfs)
        inflow        R_t + N_t (cfs)
        outflow_obs   observed outflow from the validation gauges (cfs)
        approved      True if every gauge value used in the row is USGS-approved
    df.attrs["k"] holds the fitted (or configured) natural scale factor.
    """
    raw_dir = Path(raw_dir)
    cfg = plant["inflow"]
    reg, nat, val = cfg["regulated"], cfg["natural"], cfg["validation"]

    gauges = {s: load_gauge(raw_dir, s) for s in {reg["site"], nat["site"], val["outflow_site"], val["subtract_site"]}}
    lag = int(reg["lag_h"])

    regulated = gauges[reg["site"]]["cfs"].shift(lag)
    proxy = gauges[nat["site"]]["cfs"]
    outflow = gauges[val["outflow_site"]]["cfs"] - val["subtract_scale"] * gauges[val["subtract_site"]]["cfs"]
    approved = (gauges[reg["site"]]["approved"].shift(lag, fill_value=False)
                & gauges[nat["site"]]["approved"]
                & gauges[val["outflow_site"]]["approved"]
                & gauges[val["subtract_site"]]["approved"])

    k = fit_k(regulated, proxy, outflow) if nat["scale"] == "auto" else float(nat["scale"])

    node = plant["price"]["node_id"]
    lmp = isone.to_hourly(isone.load_raw(raw_dir / "isone" / f"da_{node}.csv"))

    df = pd.DataFrame({
        "lmp_da": lmp,
        "regulated": regulated,
        "proxy": proxy,
        "natural": k * proxy,
        "outflow_obs": outflow,
        "approved": approved,
    })
    df["inflow"] = df["regulated"] + df["natural"]
    df["approved"] = df["approved"].astype("boolean").fillna(False).astype(bool)
    df = df[["lmp_da", "regulated", "proxy", "natural", "inflow", "outflow_obs", "approved"]]
    df.index.name = "t"
    df.attrs["k"] = k
    return df


def fit_k(regulated, proxy, outflow):
    """Scale factor for the natural proxy so that mean(R + k·proxy) = mean(outflow).

    Uses only hours where all three series are present.
    """
    ok = regulated.notna() & proxy.notna() & outflow.notna()
    return float((outflow[ok] - regulated[ok]).mean() / proxy[ok].mean())


def save_hourly(df, plant, out_dir=PROCESSED):
    """Write the hourly table to data/processed/<plant>_hourly.csv; returns the path."""
    path = Path(out_dir) / f"{plant['name']}_hourly.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return path


def load_hourly(plant, in_dir=PROCESSED):
    """Read the table written by save_hourly."""
    return pd.read_csv(Path(in_dir) / f"{plant['name']}_hourly.csv", index_col="t", parse_dates=["t"])


def check_balance(df, plant):
    """Daily water balance of the decomposition against observed outflow.

    If I = R + N is right, daily mean (inflow − outflow) is the pond's storage change
    divided by 24 h. It should average ~0 and fit within the storage band.

    Outputs: DataFrame per complete day with inflow, outflow_obs, resid (cfs, daily mean),
             within_band (|resid| × 24 h ≤ band volume), and approved (all hours approved).
    """
    cols = df[["inflow", "outflow_obs"]]
    daily = cols.resample("D").mean()
    complete = cols.notna().all(axis=1).resample("D").sum() == 24
    daily = daily[complete]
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


def load_gauge(raw_dir, site):
    """Hourly gauge table with short gaps interpolated."""
    h = usgs.to_hourly(usgs.load_raw(raw_dir / "usgs" / f"{site}.csv"))
    h["cfs"] = h["cfs"].interpolate(limit=MAX_GAP_H, limit_area="inside")
    return h
