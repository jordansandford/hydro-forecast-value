"""Rolling-window operation.

For each day: forecast inflow for the window, solve the window LP, commit day 1's hourly
schedule, play it against actual inflow (deviating only to stay within the pond
range, and spilling only what the pond cannot hold), settle it, and start the next day from
the realized pond level. Two-settlement pays
the schedule the day-ahead price and the deviation from it the real-time price. The schedule
is fixed lead_h hours before the day starts, on the forecast made then and the pond level
projected then; at midnight, with the pond level measured, when lead_h is 0.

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
SETTINGS = ["plant", "start", "end", "forecast", "window_days", "releases", "mu_scale", "storage_scale", "lead_h",
            "settlement"]
SETTLEMENTS = ("two-settlement", "day-ahead")


def inputs_for_run(plant, start, end, window_days, lead_h):
    """The inputs a run over [start, end] needs: from far enough before it for the first day's water
    value (MU_LOOKBACK_DAYS of prices) and persistence forecast (PERSISTENCE_H of inflow before
    the schedule is fixed), to window_days after it for the last day's look-ahead."""
    before = max(pd.Timedelta(days=MU_LOOKBACK_DAYS), pd.Timedelta(hours=PERSISTENCE_H + lead_h))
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

    Follows the planned turbine flow unless a hard rule would be broken:
      below min(F_min, inflow) -> raise turbine flow to it (the plan's floor used forecast inflow)
      pond too full            -> raise turbine flow up to capacity, then spill the rest
      pond too empty           -> cut spill, then turbine flow, down to min(F_min, inflow)
    The ramp limit is not enforced on these forced deviations.

    A planned spill is carried out only for water the pond cannot hold, or that the minimum or
    release flow needs. Spill is not sold, so nothing commits the plant to it: a plan made on a
    forecast above turbine capacity spills water that the gates would never pass if it did not arrive.

    Outputs: dict of arrays q, s, v (end-of-hour storage), forced (True where turbine flow left the
             plan) and release_short (cfs below the required release, after deviations)
    """
    p = plant["model"]
    H = len(inflow)
    release = np.zeros(H) if release_flow is None else np.asarray(release_flow, float)
    q, s, v = np.array(q_plan, float), np.array(s_plan, float), np.zeros(H)
    v_prev = v0
    for t in range(H):
        floor = min(p["f_min"], inflow[t])
        will_not_fit = v_prev + inflow[t] - q[t] - p["v_max"]
        s[t] = min(s[t], max(will_not_fit, max(floor, release[t]) - q[t], 0.0))
        if q[t] + s[t] < floor - TOL:
            q[t] = floor - s[t]
        vt = v_prev + inflow[t] - q[t] - s[t]
        if vt > p["v_max"] + TOL:
            extra = vt - p["v_max"]
            add_q = min(extra, p["q_max"] - q[t])
            q[t] += add_q
            s[t] += extra - add_q
        elif vt < p["v_min"] - TOL:
            short = p["v_min"] - vt
            cut = max(0.0, min(short, q[t] + s[t] - floor))
            cut_s = min(cut, s[t])
            s[t] -= cut_s
            q[t] -= cut - cut_s
        v[t] = v_prev + inflow[t] - q[t] - s[t]
        v_prev = v[t]
    forced = np.abs(q - np.asarray(q_plan, float)) > TOL
    release_short = np.maximum(release - (q + s), 0)
    return {"q": q, "s": s, "v": v, "forced": forced, "release_short": release_short}


def projected_start(plant, day_before, inflow_fc, lead_h):
    """Pond level (cfs·h) and turbine flow (cfs) expected at the start of a day whose schedule is
    fixed lead_h hours earlier: the rest of the day before's committed schedule, played against
    the forecast inflow from the pond level at that time, with the real-time rules.

    day_before holds that day's v0 and its 24-hour arrays v, q_plan, s_plan and release_flow.
    """
    done = COMMIT_H - lead_h  # hours of the day before that have already run
    v_now = day_before["v0"] if done == 0 else day_before["v"][done - 1]
    ahead = realize_day(plant, day_before["q_plan"][done:], day_before["s_plan"][done:], inflow_fc, v_now,
                        day_before["release_flow"][done:])
    return ahead["v"][-1], ahead["q"][-1]


def two_settlement_revenue(plant, lmp_da, lmp_rt, q_plan, q):
    """Revenue per hour ($): the committed schedule is paid the day-ahead price, and the difference
    between actual and scheduled generation is paid, or bought back, at the real-time price."""
    eta = plant["model"]["eta"]
    return lmp_da * eta * q_plan + lmp_rt * eta * (q - q_plan)


def run_rolling(plant, inputs, start, end, forecast, window_days, releases, mu_scale, lead_h, settlement, solver="highs"):
    """Simulate daily rolling operation from `start` to `end` (inclusive days).

    inputs are those of inputs_for_run, for the longest window and lead run on them. mu_scale
    multiplies μ in the solves only. Each day's schedule is fixed lead_h hours before the day starts,
    on the forecast made then, and its plan starts from the pond level projected then (the first
    day starts from the run's given level). settlement is one of SETTLEMENTS; two-settlement
    needs real-time prices for every simulated day.

    Outputs: (hourly table of the committed and realized schedule, log with one row per daily solve)
    """
    if settlement not in SETTLEMENTS:
        raise ValueError(f"unknown settlement {settlement!r}; use one of {SETTLEMENTS}")
    if not 0 <= lead_h <= COMMIT_H:
        raise ValueError(f"lead_h must be between 0 and {COMMIT_H}")
    p = plant["model"]
    H = 24 * window_days
    release_all = release_schedule(plant, inputs.index) if releases else pd.Series(0.0, index=inputs.index)
    v0, prev_q = p["v_start"], None
    today = slice(0, COMMIT_H)
    day_before = None
    hourly, log = [], []

    for day in pd.date_range(start, end, freq="D"):
        t0 = day.normalize()
        window = inputs.loc[t0: t0 + pd.Timedelta(hours=H - 1)]
        if len(window) != H or window[["lmp_da", "inflow"]].isna().any().any():
            raise ValueError(f"incomplete data for the window starting {t0.date()}")
        if settlement == "two-settlement" and window["lmp_rt"].iloc[today].isna().any():
            raise ValueError(f"no real-time prices to settle {t0.date()}")
        fc_from_fixing = inflow_forecast(plant, inputs, t0 - pd.Timedelta(hours=lead_h), lead_h + H, forecast)
        inflow_fc = fc_from_fixing[lead_h:]
        release_flow = release_all.loc[window.index].to_numpy()
        mu = mu_scale * water_value(plant, inputs, t0)

        v0_plan, prev_q_plan = v0, prev_q
        if lead_h > 0 and day_before is not None:
            v0_plan, prev_q_plan = projected_start(plant, day_before, fc_from_fixing[:lead_h], lead_h)
        try:
            plan, waived = solve_window(plant, window["lmp_da"], inflow_fc, v0_plan, mu, release_flow, prev_q_plan, solver), False
        except InfeasibleWindow:  # rule hierarchy: waive the ramp link to the previous day
            plan, waived = solve_window(plant, window["lmp_da"], inflow_fc, v0_plan, mu, release_flow, None, solver), True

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
        log.append({"day": t0.date(), "mu": mu, "obj": plan["obj"], "v0": v0, "v0_plan": v0_plan, "ramp_waived": waived,
                    "solve_time": plan["solve_time"]})

        day_before = {"v0": v0, "v": realized["v"], "q_plan": plan["q"][today], "s_plan": plan["s"][today],
                      "release_flow": release_flow[today]}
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
    spill bounds, or minimum flow, or spills from a pond with room beyond what the minimum or
    release flow needs. The ramp limit is not checked: it gives way to the others."""
    p = plant["model"]
    outflow = hourly["q"] + hourly["s"]
    v_before = hourly["v"].shift(1, fill_value=p["v_start"])
    required = np.maximum(np.minimum(p["f_min"], hourly["inflow"]), hourly["release_flow"])
    has_room = hourly["v"] < p["v_max"] - CHECK_TOL
    broken_by = {
        "water balance": (hourly["v"] - (v_before + hourly["inflow"] - outflow)).abs(),
        "pond below its range": p["v_min"] - hourly["v"],
        "pond above its range": hourly["v"] - p["v_max"],
        "turbine flow below zero": -hourly["q"],
        "turbine flow above capacity": hourly["q"] - p["q_max"],
        "spill below zero": -hourly["s"],
        "outflow below minimum flow": np.minimum(p["f_min"], hourly["inflow"]) - outflow,
        "spill from a pond with room": np.minimum(hourly["s"], outflow - required).where(has_room, 0.0),
    }
    for rule, amount in broken_by.items():
        if amount.max() > CHECK_TOL:
            raise RuntimeError(f"{rule} by {amount.max():.4g} (cfs or cfs·h) at {amount.idxmax()}")


def run_case(plant, inputs, start, end, forecast, window_days, releases, mu_scale, lead_h, settlement):
    """Simulate one case from `start` to `end` (inclusive days) and summarize it.

    Outputs: (row, hourly). row holds the case's SETTINGS, its period totals and its solve statistics.
    """
    t_start = time.time()
    hourly, log = run_rolling(plant, inputs, start, end, forecast, window_days, releases, mu_scale, lead_h, settlement)
    row = {
        "plant": plant["name"],
        "start": str(pd.Timestamp(start).date()),
        "end": str(pd.Timestamp(end).date()),
        "forecast": forecast,
        "window_days": window_days,
        "releases": releases,
        "mu_scale": mu_scale,
        "storage_scale": plant["model"]["storage_scale"],
        "lead_h": lead_h,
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
