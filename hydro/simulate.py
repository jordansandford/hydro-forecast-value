"""Rolling-window operation.

Each day at midnight: forecast inflow for the window, solve the window LP, commit day 1's
hourly schedule, play it against actual inflow (deviating only to stay within the pond
range), settle it, and start the next day from the realized pond level. Two-settlement pays
the schedule the day-ahead price and the deviation from it the real-time price.

Rule hierarchy: the pond range and minimum flow are hard; the ramp limit gives way when it
conflicts with them. In the real-time step, forced deviations ignore the ramp. At the day
boundary, if the turbine flow inherited from the previous day makes the window infeasible
(e.g. turbines high, pond nearly empty, less inflow than expected), the ramp link to that
previous hour is waived for that day only; such days are logged (ramp_waived).
"""

import time

import numpy as np
import pandas as pd

from hydro.forecasts import inflow_forecast
from hydro.inputs import build_inputs
from hydro.model import InfeasibleWindow, solve_window
from hydro.plant import CFS_H_PER_AF
from hydro.settings import COMMIT_H, MU_LOOKBACK_DAYS, PERSISTENCE_H

TOL = 1e-6  # cfs·h beyond a pond limit before the real-time step deviates
CHECK_TOL = 1e-3  # cfs or cfs·h by which a realized schedule may miss a hard rule (solver precision)
# The columns that identify a case in a results table.
SETTINGS = ["plant", "start", "end", "forecast", "window_days", "releases", "mu_scale", "storage_scale", "settlement"]
SETTLEMENTS = ("two-settlement", "day-ahead")


def inputs_for_run(plant, start, end, window_days):
    """The inputs a run over [start, end] needs: from far enough before it for the first day's water
    value (MU_LOOKBACK_DAYS of prices) and persistence forecast (PERSISTENCE_H of inflow), to
    window_days after it for the last day's look-ahead."""
    before = max(pd.Timedelta(days=MU_LOOKBACK_DAYS), pd.Timedelta(hours=PERSISTENCE_H))
    return build_inputs(plant, (pd.Timestamp(start) - before).normalize(), pd.Timestamp(end) + pd.Timedelta(days=window_days))


def release_schedule(plant, index):
    """Required recreational release flow per hour (cfs; 0 where none) from the plant's fixed calendar."""
    recreation = plant.get("recreation")
    flow = pd.Series(0.0, index=index)
    if not recreation:
        return flow
    start_h, end_h = recreation["hours"]
    on = index.day_name().str.lower().isin(recreation["calendar"]) & (index.hour >= start_h) & (index.hour < end_h)
    flow[on] = recreation["flow_cfs"]
    return flow


def water_value(plant, inputs, t0):
    """μ ($/cfs·h): η × mean day-ahead LMP over the year before t0 (past prices only)."""
    past = inputs.loc[t0 - pd.Timedelta(days=MU_LOOKBACK_DAYS): t0 - pd.Timedelta(hours=1), "lmp_da"]
    if past.count() < 24 * MU_LOOKBACK_DAYS:
        raise ValueError(f"the water value at {t0} needs {MU_LOOKBACK_DAYS} days of prices before it")
    return plant["model"]["eta"] * past.mean()


def realize_day(plant, q_plan, s_plan, inflow, v0, release_flow=None):
    """Play a committed schedule against actual inflow, hour by hour.

    Follows the plan unless a hard rule would be broken:
      below min(F_min, inflow) -> raise turbine flow to it (the plan's floor used forecast inflow)
      pond too full            -> raise turbine flow up to capacity, then spill the rest
      pond too empty           -> cut spill, then turbine flow, down to min(F_min, inflow)
    The ramp limit is not enforced on these forced deviations.

    Outputs: dict of arrays q, s, v (end-of-hour storage), forced (bool) and release_short
             (cfs below the required release, after deviations)
    """
    p = plant["model"]
    H = len(inflow)
    release = np.zeros(H) if release_flow is None else np.asarray(release_flow, float)
    q, s, v = np.array(q_plan, float), np.array(s_plan, float), np.zeros(H)
    forced = np.zeros(H, bool)
    v_prev = v0
    for t in range(H):
        floor = min(p["f_min"], inflow[t])
        if q[t] + s[t] < floor - TOL:
            q[t] = floor - s[t]
            forced[t] = True
        vt = v_prev + inflow[t] - q[t] - s[t]
        if vt > p["v_max"] + TOL:
            extra = vt - p["v_max"]
            add_q = min(extra, p["q_max"] - q[t])
            q[t] += add_q
            s[t] += extra - add_q
            forced[t] = True
        elif vt < p["v_min"] - TOL:
            short = p["v_min"] - vt
            cut = max(0.0, min(short, q[t] + s[t] - floor))
            cut_s = min(cut, s[t])
            s[t] -= cut_s
            q[t] -= cut - cut_s
            forced[t] = True
        v[t] = v_prev + inflow[t] - q[t] - s[t]
        v_prev = v[t]
    release_short = np.maximum(release - (q + s), 0)
    return {"q": q, "s": s, "v": v, "forced": forced, "release_short": release_short}


def two_settlement_revenue(plant, lmp_da, lmp_rt, q_plan, q):
    """Revenue per hour ($): the committed schedule is paid the day-ahead price, and the difference
    between actual and scheduled generation is paid, or bought back, at the real-time price."""
    eta = plant["model"]["eta"]
    return lmp_da * eta * q_plan + lmp_rt * eta * (q - q_plan)


def run_rolling(plant, inputs, start, end, forecast, window_days, releases, mu_scale, settlement, solver="highs"):
    """Simulate daily rolling operation from `start` to `end` (inclusive days).

    inputs are those of inputs_for_run, for the longest window run on them. mu_scale multiplies μ in the solves only. settlement is
    one of SETTLEMENTS; two-settlement needs real-time prices for every simulated day.

    Outputs: (hourly table of the committed and realized schedule, log with one row per daily solve)
    """
    if settlement not in SETTLEMENTS:
        raise ValueError(f"unknown settlement {settlement!r}; use one of {SETTLEMENTS}")
    p = plant["model"]
    H = 24 * window_days
    release_all = release_schedule(plant, inputs.index) if releases else pd.Series(0.0, index=inputs.index)
    v0, prev_q = p["v_start"], None
    today = slice(0, COMMIT_H)
    hourly, log = [], []

    for day in pd.date_range(start, end, freq="D"):
        t0 = day.normalize()
        window = inputs.loc[t0: t0 + pd.Timedelta(hours=H - 1)]
        if len(window) != H or window[["lmp_da", "inflow"]].isna().any().any():
            raise ValueError(f"incomplete data for the window starting {t0.date()}")
        if settlement == "two-settlement" and window["lmp_rt"].iloc[today].isna().any():
            raise ValueError(f"no real-time prices to settle {t0.date()}")
        inflow_fc = inflow_forecast(plant, inputs, t0, H, forecast)
        release_flow = release_all.loc[window.index].to_numpy()
        mu = mu_scale * water_value(plant, inputs, t0)

        try:
            plan, waived = solve_window(plant, window["lmp_da"], inflow_fc, v0, mu, release_flow, prev_q, solver), False
        except InfeasibleWindow:  # rule hierarchy: waive the ramp link to the previous day
            plan, waived = solve_window(plant, window["lmp_da"], inflow_fc, v0, mu, release_flow, None, solver), True

        inflow = window["inflow"].to_numpy()[today]
        realized = realize_day(plant, plan["q"][today], plan["s"][today], inflow, v0, release_flow[today])
        hourly.append(pd.DataFrame({
            "lmp_da": window["lmp_da"].to_numpy()[today], "lmp_rt": window["lmp_rt"].to_numpy()[today],
            "inflow": inflow,
            "inflow_fc": inflow_fc[today], "release_flow": release_flow[today],
            "q_plan": plan["q"][today], "s_plan": plan["s"][today],
            "q": realized["q"], "s": realized["s"], "v": realized["v"],
            "forced": realized["forced"], "release_short": realized["release_short"],
        }, index=window.index[today]))
        log.append({"day": t0.date(), "mu": mu, "obj": plan["obj"], "v0": v0, "ramp_waived": waived,
                    "solve_time": plan["solve_time"]})

        v0, prev_q = realized["v"][-1], realized["q"][-1]

    out = pd.concat(hourly)
    out.index.name = "t"
    out["elev_ft"] = plant["reservoir"]["band_ft"][0] + out["v"] / p["cfs_h_per_ft"]
    if settlement == "two-settlement":
        out["revenue"] = two_settlement_revenue(plant, out["lmp_da"], out["lmp_rt"], out["q_plan"], out["q"])
    else:
        out["revenue"] = out["lmp_da"] * p["eta"] * out["q"]
    assert_hard_rules(plant, out)
    return out, pd.DataFrame(log)


def assert_hard_rules(plant, hourly):
    """Stop the run if the realized schedule breaks water balance, the pond range, the turbine and
    spill bounds, or minimum flow. The ramp limit is not checked: it gives way to the others."""
    p = plant["model"]
    outflow = hourly["q"] + hourly["s"]
    v_before = hourly["v"].shift(1, fill_value=p["v_start"])
    broken_by = {
        "water balance": (hourly["v"] - (v_before + hourly["inflow"] - outflow)).abs(),
        "pond below its range": p["v_min"] - hourly["v"],
        "pond above its range": hourly["v"] - p["v_max"],
        "turbine flow below zero": -hourly["q"],
        "turbine flow above capacity": hourly["q"] - p["q_max"],
        "spill below zero": -hourly["s"],
        "outflow below minimum flow": np.minimum(p["f_min"], hourly["inflow"]) - outflow,
    }
    for rule, amount in broken_by.items():
        if amount.max() > CHECK_TOL:
            raise RuntimeError(f"{rule} by {amount.max():.4g} (cfs or cfs·h) at {amount.idxmax()}")


def run_case(plant, inputs, start, end, forecast, window_days, releases, mu_scale, settlement):
    """Simulate one case from `start` to `end` (inclusive days) and summarize it.

    Outputs: (row, hourly). row holds the case's SETTINGS, its period totals and its solve statistics.
    """
    t_start = time.time()
    hourly, log = run_rolling(plant, inputs, start, end, forecast, window_days, releases, mu_scale, settlement)
    row = {
        "plant": plant["name"],
        "start": str(pd.Timestamp(start).date()),
        "end": str(pd.Timestamp(end).date()),
        "forecast": forecast,
        "window_days": window_days,
        "releases": releases,
        "mu_scale": mu_scale,
        "storage_scale": plant["model"]["storage_scale"],
        "settlement": settlement,
        **period_metrics(plant, inputs, hourly),
        "ramp_waived_days": int(log["ramp_waived"].sum()),
        "solves": len(log),
        "solve_ms": 1000 * log["solve_time"].mean(),
        "wall_s": time.time() - t_start,
    }
    return row, hourly


def loss_vs_perfect(table):
    """Add loss_usd and loss_pct: storage-adjusted revenue below the perfect-foresight case that
    shares every other setting (NaN where there is none)."""
    others = [c for c in SETTINGS if c != "forecast"]
    perfect = table.loc[table["forecast"] == "perfect", [*others, "adj_revenue"]]
    out = table.merge(perfect.rename(columns={"adj_revenue": "perfect"}), on=others, how="left")
    out["loss_usd"] = out["perfect"] - out["adj_revenue"]
    out["loss_pct"] = 100 * out["loss_usd"] / out["perfect"]
    return out.drop(columns="perfect")


def end_water_value(plant, inputs, hourly):
    """μ ($/cfs·h) for valuing the water a simulated period leaves behind: the water value just
    after its last hour, i.e. from the year of prices up to the end of the period."""
    return water_value(plant, inputs, hourly.index[-1] + pd.Timedelta(hours=1))


def period_metrics(plant, inputs, hourly, v_before=None):
    """Totals for a simulated period, with revenue adjusted for the change in stored water.

    adj_revenue = revenue + μ × (end storage − start storage), so cases that end with more or
    less water are compared fairly. v_before is the storage just before the period (cfs·h); the
    default is a run's starting storage.
    """
    v_before = plant["model"]["v_start"] if v_before is None else v_before
    storage_value = end_water_value(plant, inputs, hourly) * (hourly["v"].iloc[-1] - v_before)
    return {
        "revenue": hourly["revenue"].sum(),
        "storage_change_value": storage_value,
        "adj_revenue": hourly["revenue"].sum() + storage_value,
        "spill_af": hourly["s"].sum() / CFS_H_PER_AF,
        "forced_h": int(hourly["forced"].sum()),
        "release_short_h": int((hourly["release_short"] > 1).sum()),
    }


def daily_adjusted_revenue(plant, inputs, hourly, v_before=None):
    """adj_revenue by day: each day's revenue plus μ × its change in stored water, with the same μ
    and v_before as period_metrics, so the days sum to the period's adj_revenue."""
    v_end = hourly["v"].resample("D").last()
    v_begin = v_end.shift(1, fill_value=plant["model"]["v_start"] if v_before is None else v_before)
    return hourly["revenue"].resample("D").sum() + end_water_value(plant, inputs, hourly) * (v_end - v_begin)
