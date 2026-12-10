"""Rolling-window operation.

Each day: forecast inflow for the window, solve it, commit the first day's hourly schedule, play
that schedule against actual inflow, settle it, and start the next day from the realized pond
level.

What a plan sees. The forecast covers the window's first forecast_days and upstream releases are
known for its first known_days; after them each inflow component is its seasonal mean, the same
for every forecast. Prices are known for the first price_days, and after them are the mean price
of the year before, the one μ is built from. The schedule is fixed lead_h hours before its day
starts, on the forecast made then and the pond level projected then; at midnight, on the pond
level measured, when lead_h is 0.

Settlement. Two-settlement pays the schedule the day-ahead price and the deviation from it the
real-time price.

Rule hierarchy. The pond range and minimum flow are hard; a recreational release gives way to
them, and the ramp limit to all three.
- In real time the schedule is left only to keep a hard rule. Those forced deviations ignore the
  ramp, a release is cut short before the pond leaves its range, and a planned spill is made only
  for water the pond cannot hold or a required flow needs.
- At the day boundary, the turbine flow inherited from the day before can make the window
  infeasible (turbines high, pond nearly empty, less inflow than expected). The ramp link to that
  hour is then waived for the day; if the window's releases still cannot all be met, it is
  planned without the latest of them.
- A release its own day's plan gives up is cancelled: the schedule is public a day ahead, so it
  is not attempted in real time.
Such days are logged (ramp_waived, release_cancelled).

Release days are the plant's calendar, or chosen: each period of a number of weeks owes a number
of releases among its release days.
- A day is announced, as held or not, a notice period before its schedule is fixed. Until then
  it is open and each plan chooses it anew.
- A release is announced only if the plan making the announcement holds it, so one cancelled
  after that was undone by a newer forecast.
- A period owes again a release that was cancelled or cut short, for as long as one of its days
  is still open; one that cannot hold what it owes misses it.
- A schedule fixed before the day before has run takes that day's release as delivered.
- A period that runs past the window is planned with ψ, the value of a release made now in place
  of a later one.
"""

import numpy as np
import pandas as pd

from hydro.forecasts import inflow_forecast
from hydro.inputs import build_inputs, seasonal_inflow
from hydro.model import InfeasibleWindow, solve_window
from hydro.releases import owed_releases, period_quotas, period_start, release_values
from hydro.settings import COMMIT_H, MU_LOOKBACK_DAYS, PERSISTENCE_H, RELEASE_COST_DAYS_AROUND

TOL = 1e-6  # cfs·h beyond a pond limit before the real-time step deviates
CHECK_TOL = 1e-3  # cfs or cfs·h by which a realized schedule may miss a hard rule (solver precision)
SETTLEMENTS = ("two-settlement", "day-ahead")
WHOLE_PERIOD = "whole-period"  # in place of a forecast: one LP over the whole period, the bound on any plan


def inputs_for_run(plant, start, end, window_days, lead_h):
    """The inputs a run over [start, end] needs: from far enough before it for the first day's water
    value (MU_LOOKBACK_DAYS of prices) and persistence forecast (PERSISTENCE_H of inflow before
    the schedule is fixed), to window_days after it for the last day's look-ahead."""
    before = max(pd.Timedelta(days=MU_LOOKBACK_DAYS), pd.Timedelta(hours=PERSISTENCE_H + lead_h))
    return build_inputs(plant, (pd.Timestamp(start) - before).normalize(), pd.Timestamp(end) + pd.Timedelta(days=window_days))


def past_price(inputs, t0):
    """Mean day-ahead LMP ($/MWh) over the year before t0: what a plan assumes of a price it cannot see."""
    past = inputs.loc[t0 - pd.Timedelta(days=MU_LOOKBACK_DAYS): t0 - pd.Timedelta(hours=1), "lmp_da"]
    if past.count() < 24 * MU_LOOKBACK_DAYS:
        raise ValueError(f"the water value at {t0} needs {MU_LOOKBACK_DAYS} days of prices before it")
    return past.mean()


def water_value(plant, inputs, t0):
    """μ ($/cfs·h): η × mean day-ahead LMP over the year before t0 (past prices only)."""
    return plant["model"]["eta"] * past_price(inputs, t0)


def planning_prices(lmp, known_h, later_price):
    """The prices ($/MWh) a plan sees: the actual ones for its first known_h hours, later_price after them."""
    prices = np.array(lmp, float)
    prices[known_h:] = later_price
    return prices


def release_costs(plant, inputs, release_flow, release_days, solver="highs"):
    """Cost ($) of a release on each release day, for ψ. A plan of the days around it
    (RELEASE_COST_DAYS_AROUND either side), on the inflow and prices that arrived and from the
    pond's starting level, is solved without the release and with it; the cost is the difference
    between their objectives. No forecast enters, so every forecast is given the same ψ. A day
    with no feasible plan, or without the data for one, is left out."""
    H = 24 * (2 * RELEASE_COST_DAYS_AROUND + 1)
    costs = {}
    for day in release_days:
        t0 = day - pd.Timedelta(days=RELEASE_COST_DAYS_AROUND)
        window = inputs.loc[t0: t0 + pd.Timedelta(hours=H - 1)]
        priced = t0 - pd.Timedelta(days=MU_LOOKBACK_DAYS) >= inputs.index[0]  # the plan's water value has its year of prices
        if not priced or len(window) < H or window[["lmp_da", "inflow"]].isna().any().any():
            continue
        release = release_flow.loc[window.index].where(window.index.normalize() == day, 0.0).to_numpy()
        plans = []
        for flow in (None, release):
            try:
                plans.append(solve_window(plant, window["lmp_da"], window["inflow"], plant["model"]["v_start"],
                                          water_value(plant, inputs, t0), flow, None, solver)["obj"])
            except InfeasibleWindow:  # no plan can hold it: not a day a release would be put on
                break
        if len(plans) == 2:
            costs[day] = plans[0] - plans[1]
    return pd.Series(costs)


def plan_window(plant, prices, inflow_fc, v0, mu, release_flow, announced, owed, psi, prev_q, solver="highs"):
    """Solve a planning window of whole days. When no schedule satisfies every rule, rules give way
    in the order of the hierarchy until one does: first the ramp link to the hour before the
    window, then the releases its periods owe on days still open, then the announced releases,
    the latest day's first. release_flow, announced, owed and psi are solve_window's.

    Outputs: (plan, whether the ramp link was waived)
    """
    announced, owed = dict(announced), list(owed)
    links = [prev_q] if prev_q is None else [prev_q, None]
    while True:
        for link in links:
            try:
                return solve_window(plant, prices, inflow_fc, v0, mu, release_flow, link, solver, announced, owed, psi), link != prev_q
            except InfeasibleWindow:
                pass
        held = [day for day, z in announced.items() if z]
        if any(n > after for _, n, after in owed):
            owed = [(days, n, n) for days, n, after in owed]
        elif held:
            announced[max(held)] = 0
        else:
            raise InfeasibleWindow("no feasible schedule for this window, its ramp link and releases waived")


def realize_day(plant, q_plan, s_plan, inflow, v0, release_flow=None):
    """Play a committed schedule against actual inflow, hour by hour.

    Follows the planned turbine flow unless a hard rule would be broken:
      below min(F_min, inflow) -> raise turbine flow to it (the plan's floor used forecast inflow)
      pond too full            -> raise turbine flow up to capacity, then spill the rest
      pond too empty           -> cut spill, then turbine flow, down to min(F_min, inflow)
    The ramp limit is not enforced on these forced deviations.

    A planned spill is carried out only for water the pond cannot hold, or that the minimum or
    release flow needs: spill is not sold, so nothing commits the plant to it.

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


def run_rolling(plant, inputs, start, end, forecast, window_days, forecast_days, known_days, price_days,
                forecast_components, release_flow, release_pick, release_period_weeks, release_notice_days, release_psi,
                mu_scale, lead_h, settlement, error_scale, solver="highs"):
    """Simulate daily rolling operation from `start` to `end` (inclusive days), as the module
    docstring describes it.

    inputs                those of inputs_for_run, for the longest window and lead run on them
    forecast              the forecast method (hydro.forecasts.FORECASTS)
    window_days           days each plan covers
    forecast_days         days of the window the forecast covers; seasonal means after them
    known_days            days of the window the known components are known; seasonal means after
    price_days            days of the window with known prices; the past year's mean after them
    forecast_components   names of the components the forecast must predict; the rest are known
    release_flow          flow a recreational release holds, per hour of inputs (cfs; 0 where none)
    release_pick          releases a period owes among its release days, chosen by the plans; None
                          holds one on every release day. A period cut short owes its share
    release_period_weeks  weeks in a period; 0 is the whole season
    release_notice_days   days before its schedule is fixed that a release day is announced
    release_psi           rule for ψ in a period that runs past the window (releases.release_value)
    mu_scale              multiplies μ in the solves only
    lead_h                hours before a day starts that its schedule is fixed. The first day
                          starts from the run's given pond level
    settlement            one of SETTLEMENTS; two-settlement needs real-time prices for every day
    error_scale           multiplies the forecast's error (hydro.forecasts)

    Outputs: (hourly table of the committed and realized schedule, log with one row per daily solve)
    """
    if settlement not in SETTLEMENTS:
        raise ValueError(f"unknown settlement {settlement!r}; use one of {SETTLEMENTS}")
    if not 0 <= lead_h <= COMMIT_H:
        raise ValueError(f"lead_h must be between 0 and {COMMIT_H}")
    if price_days < 1:
        raise ValueError("price_days must be at least 1: the committed day is planned on its own prices")
    p = plant["model"]
    H = 24 * window_days
    seasonal = seasonal_inflow(plant, inputs.index) if min(forecast_days, known_days) < window_days else None
    v0, prev_q = p["v_start"], None
    today = slice(0, COMMIT_H)
    day_before = None
    hourly, log = [], []
    if release_pick is not None:  # release days to choose end with the run: none after it can hold what a period owes
        release_flow = release_flow.where(release_flow.index < pd.Timestamp(end).normalize() + pd.Timedelta(days=1), 0.0)
    by_day = (release_flow.loc[pd.Timestamp(start).normalize():] > 0).resample("D").max()
    release_days = by_day.index[by_day]
    periods = period_start(plant, release_days, release_period_weeks) if len(release_days) else release_days
    quotas = period_quotas(plant, release_days, periods, release_pick, release_period_weeks)
    costs = None  # of a release on each release day, worked out once a period runs past a window
    # Release days decided, with their z_d (a calendar's are public from the start), and those whose release met its flow
    announced, delivered = dict.fromkeys(release_days, 1) if release_pick is None else {}, set()

    for day in pd.date_range(start, end, freq="D"):
        t0 = day.normalize()
        window = inputs.loc[t0: t0 + pd.Timedelta(hours=H - 1)]
        if len(window) != H or window[["lmp_da", "inflow"]].isna().any().any():
            raise ValueError(f"incomplete data for the window starting {t0.date()}")
        if settlement == "two-settlement" and window["lmp_rt"].iloc[today].isna().any():
            raise ValueError(f"no real-time prices to settle {t0.date()}")
        fc_from_fixing = inflow_forecast(plant, inputs, t0 - pd.Timedelta(hours=lead_h), lead_h + H, forecast,
                                         lead_h + 24 * forecast_days, lead_h + 24 * known_days, seasonal,
                                         forecast_components, error_scale)
        inflow_fc = fc_from_fixing[lead_h:]
        days = pd.date_range(t0, periods=window_days)
        release = release_flow.loc[window.index].to_numpy()
        day_before_due = lead_h > 0 and announced.get(t0 - pd.Timedelta(days=1)) == 1  # still to run when this schedule is fixed
        believed = delivered | {t0 - pd.Timedelta(days=1)} if day_before_due else delivered
        z_announced, owed = owed_releases(days, release_days, periods, quotas, announced, believed)
        if any(after for _, _, after in owed) and costs is None:
            costs = release_costs(plant, inputs, release_flow, release_days, solver)
        psi = release_values(days, release_days, periods, z_announced, owed, costs, release_psi)
        past = past_price(inputs, t0)
        mu = mu_scale * p["eta"] * past
        prices = planning_prices(window["lmp_da"], 24 * price_days, past)

        v0_plan, prev_q_plan = v0, prev_q
        if lead_h > 0 and day_before is not None:
            v0_plan, prev_q_plan = projected_start(plant, day_before, fc_from_fixing[:lead_h], lead_h)
        plan, ramp_waived = plan_window(plant, prices, inflow_fc, v0_plan, mu, release, z_announced, owed, psi, prev_q_plan, solver)
        for i, z in plan["z"].items():  # a release is announced only if the plan holds it
            if i <= release_notice_days and days[i] not in announced:
                announced[days[i]] = z
        due = announced.get(t0, 0) == 1
        cancelled = due and plan["z"][0] == 0
        if cancelled:
            announced[t0] = 0
        required = release[today] * due

        inflow = window["inflow"].to_numpy()[today]
        realized = realize_day(plant, plan["q"][today], plan["s"][today], inflow, v0, required)
        if due and not cancelled and not (realized["release_short"] > 1).any():
            delivered.add(t0)
        hourly.append(pd.DataFrame({
            "lmp_da": window["lmp_da"].to_numpy()[today], "lmp_rt": window["lmp_rt"].to_numpy()[today],
            "inflow": inflow,
            "inflow_fc": inflow_fc[today], "release_flow": required,
            "q_plan": plan["q"][today], "s_plan": plan["s"][today],
            "q": realized["q"], "s": realized["s"], "v": realized["v"],
            "forced": realized["forced"], "release_short": realized["release_short"],
        }, index=window.index[today]))
        log.append({"day": t0.date(), "mu": mu, "obj": plan["obj"], "v_end_plan": plan["v"][-1], "v0": v0, "v0_plan": v0_plan,
                    "ramp_waived": ramp_waived, "release_cancelled": cancelled,
                    "solve_time": plan["solve_time"]})

        day_before = {"v0": v0, "v": realized["v"], "q_plan": plan["q"][today], "s_plan": plan["s"][today],
                      "release_flow": required}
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


def run_whole_period(plant, inputs, start, end, release_flow, solver="highs"):
    """One LP over all of `start` to `end` (inclusive days) on actual inflow and prices, with a
    release on every day that has a release flow: the most any plan can earn, which rolling
    perfect foresight is measured against. The water left at the end is valued as a period is
    scored, and the plan is played like any committed day.

    Outputs: as run_rolling, with the one solve in the log
    """
    p = plant["model"]
    t0 = pd.Timestamp(start).normalize()
    window = inputs.loc[t0: pd.Timestamp(end).normalize() + pd.Timedelta(hours=23)]
    if window[["lmp_da", "inflow"]].isna().any().any():
        raise ValueError(f"incomplete data between {start} and {end}")
    release_flow = release_flow.loc[window.index].to_numpy()
    inflow = window["inflow"].to_numpy()
    mu = water_value(plant, inputs, window.index[-1] + pd.Timedelta(hours=1))
    plan = solve_window(plant, window["lmp_da"], inflow, p["v_start"], mu, release_flow, None, solver)
    realized = realize_day(plant, plan["q"], plan["s"], inflow, p["v_start"], release_flow)
    out = pd.DataFrame({
        "lmp_da": window["lmp_da"], "lmp_rt": window["lmp_rt"], "inflow": inflow, "inflow_fc": inflow,
        "release_flow": release_flow, "q_plan": plan["q"], "s_plan": plan["s"],
        "q": realized["q"], "s": realized["s"], "v": realized["v"],
        "forced": realized["forced"], "release_short": realized["release_short"],
    }, index=window.index)
    out.index.name = "t"
    out["elev_ft"] = plant["reservoir"]["band_ft"][0] + out["v"] / p["cfs_h_per_ft"]
    out["revenue"] = out["lmp_da"] * p["eta"] * out["q"]
    assert_hard_rules(plant, out)
    log = pd.DataFrame([{"day": t0.date(), "mu": mu, "obj": plan["obj"], "v_end_plan": plan["v"][-1], "v0": p["v_start"],
                         "v0_plan": p["v_start"], "ramp_waived": False, "release_cancelled": False,
                         "solve_time": plan["solve_time"]}])
    return out, log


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
