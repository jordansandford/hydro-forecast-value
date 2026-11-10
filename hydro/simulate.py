"""Rolling-window operation (PLAN.md §4).

Each day at midnight: forecast inflow for the window, solve the window LP, commit day 1's
hourly schedule, play it against actual inflow (deviating only to stay within the pond
range), settle at the day-ahead price, and start the next day from the realized pond level.
"""

import numpy as np
import pandas as pd

from hydro.forecasts import inflow_forecast
from hydro.model import solve_window

TOL = 1e-6


def release_schedule(plant, index):
    """Required recreational release flow per hour (cfs; 0 where none) from the plant's fixed calendar."""
    rec = plant.get("recreation")
    flow = pd.Series(0.0, index=index)
    if not rec:
        return flow
    start_h, end_h = rec["hours"]
    on = index.day_name().str.lower().isin(rec["calendar"]) & (index.hour >= start_h) & (index.hour < end_h)
    flow[on] = rec["flow_cfs"]
    return flow


def water_value(plant, df, t0):
    """μ ($/cfs·h) = η × mean day-ahead LMP over the lookback days before t0 (past prices only)."""
    cfg = plant["water_value"]
    if cfg["method"] != "trailing_mean_da":
        raise ValueError(f"unknown water value method {cfg['method']!r}")
    past = df.loc[t0 - pd.Timedelta(days=cfg["lookback_days"]): t0 - pd.Timedelta(hours=1), "lmp_da"]
    return plant["model"]["eta"] * past.mean()


def realize_day(plant, q_plan, s_plan, inflow, v0, rec_flow=None):
    """Play a committed schedule against actual inflow, hour by hour.

    Follows the plan unless the pond would leave its range:
      too full  -> raise turbine flow up to capacity, then spill the rest
      too empty -> cut spill, then turbine flow, down to min(F_min, inflow)
    The ramp limit is not enforced on these forced deviations.

    Outputs: dict of arrays q, s, v (end-of-hour storage), forced (bool), rec_short (cfs below the
             required release, after deviations)
    """
    p = plant["model"]
    H = len(inflow)
    rec = np.zeros(H) if rec_flow is None else np.asarray(rec_flow, float)
    q, s, v = np.array(q_plan, float), np.array(s_plan, float), np.zeros(H)
    forced = np.zeros(H, bool)
    v_prev = v0
    for t in range(H):
        vt = v_prev + inflow[t] - q[t] - s[t]
        if vt > p["v_max"] + TOL:
            extra = vt - p["v_max"]
            add_q = min(extra, p["q_max"] - q[t])
            q[t] += add_q
            s[t] += extra - add_q
            forced[t] = True
        elif vt < p["v_min"] - TOL:
            short = p["v_min"] - vt
            floor = min(p["f_min"], inflow[t])
            cut = max(0.0, min(short, q[t] + s[t] - floor))
            cut_s = min(cut, s[t])
            s[t] -= cut_s
            q[t] -= cut - cut_s
            forced[t] = True
        v[t] = v_prev + inflow[t] - q[t] - s[t]
        v_prev = v[t]
    rec_short = np.maximum(rec - (q + s), 0)
    return {"q": q, "s": s, "v": v, "forced": forced, "rec_short": rec_short}


def run_rolling(plant, df, start, end, method, window_days=7, releases=True, solver="highs"):
    """Simulate daily rolling operation from `start` to `end` (inclusive days).

    df must extend window_days beyond `end` (for the look-ahead) and contain the lookback
    period for the water value before `start`.

    Outputs: (hourly DataFrame, solve log DataFrame)
        hourly: lmp_da, inflow (actual), inflow_fc (forecast used), rec_flow, q_plan, s_plan,
                q, s, v, elev_ft, forced, rec_short, revenue ($)
        log:    one row per daily solve: day, mu, obj, v0, status, build/solve/total time
    """
    p = plant["model"]
    H = 24 * window_days
    rec_all = release_schedule(plant, df.index) if releases else pd.Series(0.0, index=df.index)
    v0, prev_outflow = p["v0"], None
    hourly, log = [], []

    for day in pd.date_range(start, end, freq="D"):
        t0 = day.normalize()
        win = df.loc[t0: t0 + pd.Timedelta(hours=H - 1)]
        if len(win) != H or win[["lmp_da", "inflow"]].isna().any().any():
            raise ValueError(f"incomplete data for the window starting {t0.date()}")
        fc = inflow_forecast(plant, df, t0, H, method)
        rec = rec_all.loc[win.index].to_numpy()
        mu = water_value(plant, df, t0)

        sol = solve_window(plant, win["lmp_da"], fc, v0, mu, rec, prev_outflow, solver)

        day_idx = win.index[:24]
        act = realize_day(plant, sol["q"][:24], sol["s"][:24], win["inflow"].to_numpy()[:24], v0, rec[:24])
        hourly.append(pd.DataFrame({
            "lmp_da": win["lmp_da"].to_numpy()[:24], "inflow": win["inflow"].to_numpy()[:24],
            "inflow_fc": fc[:24], "rec_flow": rec[:24], "q_plan": sol["q"][:24], "s_plan": sol["s"][:24],
            "q": act["q"], "s": act["s"], "v": act["v"], "forced": act["forced"], "rec_short": act["rec_short"],
        }, index=day_idx))
        log.append({"day": t0.date(), "mu": mu, "obj": sol["obj"], "v0": v0, "status": sol["status"],
                    "build_time": sol["build_time"], "solve_time": sol["solve_time"], "total_time": sol["total_time"]})

        v0 = act["v"][-1]
        prev_outflow = act["q"][-1] + act["s"][-1]

    out = pd.concat(hourly)
    out.index.name = "t"
    out["elev_ft"] = plant["reservoir"]["band_ft"][0] + out["v"] / p["cfs_h_per_ft"]
    out["revenue"] = out["lmp_da"] * p["eta"] * out["q"]
    return out, pd.DataFrame(log)
