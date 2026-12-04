"""Sense checks on the window LP, the real-time step and the forecasts, on cases small enough to solve by hand.

Usage (from the repo root):
    python -m scripts.check_model
"""

import numpy as np
import pandas as pd

from hydro import forecasts
from hydro.forecasts import CFS_PER_CMS, inflow_forecast, nwm_hourly
from hydro.inputs import seasonal_mean
from hydro.model import solve_window
from hydro.releases import owed_releases, period_quotas, period_start, release_schedule, release_value, week_start
from hydro.simulate import plan_window, planning_prices, projected_start, realize_day, two_settlement_revenue


def tiny_plant(**overrides):
    """A 2-hour toy plant: storage 0-10 cfs·h, turbine 5 cfs, η = 1 MWh/cfs·h, no flow limits."""
    model = {"v_min": 0.0, "v_max": 10.0, "q_max": 5.0, "f_min": 0.0, "f_ramp": 1e6, "eta": 1.0}
    model.update(overrides)
    return {"model": model}


def check(name, got, want, tol=1e-6):
    ok = np.allclose(got, want, atol=tol)
    print(f"\t{'PASS' if ok else 'FAIL'}  {name}: got {np.round(got, 4)}, want {want}")
    return ok


def main():
    results = []

    # 1. Arbitrage. 6 units of water, prices 10 then 20, no end value:
    #    run full (5) in the $20 hour and the remaining 1 in the $10 hour -> 1×10 + 5×20 = 110.
    r = solve_window(tiny_plant(), [10, 20], [0, 0], v0=6, mu=0)
    results += [check("arbitrage q", r["q"], [1, 5]), check("arbitrage obj", r["obj"], 110)]

    # 2. End-of-window water value 15 sits between the prices: hold back the $10 hour's water.
    #    q = [0, 5], 1 unit left × 15 -> 100 + 15 = 115.
    r = solve_window(tiny_plant(), [10, 20], [0, 0], v0=6, mu=15)
    results += [check("water value q", r["q"], [0, 5]), check("water value obj", r["obj"], 115)]

    # 3. Pond full and inflow 8/h with turbine 5: 6 units must spill in total and the pond ends full.
    #    (mu > 0 so keeping the water beats spilling it at the end; when in the two hours the
    #    6 units spill is a tie, so check the total.)
    r = solve_window(tiny_plant(), [10, 20], [8, 8], v0=10, mu=1)
    results += [check("spill total", r["s"].sum(), 6), check("spill q", r["q"], [5, 5]), check("spill v end", r["v"][-1], 10)]

    # 4. Minimum flow 2 with inflow 1: required outflow is min(2, 1) = 1 in each hour,
    #    even at a $0 price. Pond starts empty, so q = [1, 1].
    r = solve_window(tiny_plant(f_min=2), [0, 0], [1, 1], v0=0, mu=0)
    results += [check("min flow q+s", r["q"] + r["s"], [1, 1])]

    # 5. Ramp limit 2 from a previous outflow of 0: outflow can reach at most 2 then 4,
    #    so the $20 hour can't run at full capacity.
    r = solve_window(tiny_plant(f_ramp=2), [10, 20], [0, 0], v0=10, mu=0, prev_q=0)
    results += [check("ramp q", r["q"], [2, 4])]

    # 5b. Ramp limits turbines, not spill: pond full, previous turbine flow 0, inflow jumps to 8,
    #     ramp limit 2. Turbines can only reach 2 then 4, so the rest spills: s = [6, 4].
    r = solve_window(tiny_plant(f_ramp=2), [10, 20], [8, 8], v0=10, mu=1, prev_q=0)
    results += [check("ramp turbines q", r["q"], [2, 4]), check("ramp spill s", r["s"], [6, 4])]

    # 6. Release of 4 required in the cheap first hour: q = [4, 5] would need 9 > 6,
    #    so the release takes 4 and the $20 hour gets the remaining 2.
    r = solve_window(tiny_plant(), [10, 20], [0, 0], v0=6, mu=0, release_flow=[4, 0])
    results += [check("release q", r["q"], [4, 2])]

    # 6b. A release calendar: 4 cfs for 2 hours from 10:00 on Saturdays, in a season of 1 to 14 June.
    #     June 2024 has Saturdays on the 1st, 8th and 15th; the 15th is out of season. 2 days × 2 h × 4 = 16.
    june = pd.date_range("2024-05-25", "2024-06-20 23:00", freq="h")
    flow = release_schedule({"recreation": {"season": ["06-01", "06-14"]}}, june, ["saturday"], 4, 10, 2)
    on = flow[flow > 0].index
    results += [check("release calendar total", flow.sum(), 16), check("release calendar days", sorted(set(on.day)), [1, 8]),
                check("release calendar hours", sorted(set(on.hour)), [10, 11])]

    # 6c. Rule hierarchy, two days of 24 hours: 6 units of water, no inflow, a release of 4 in the first
    #     hour of each day needs 8. The second day's release gives way; the first is held and the
    #     remaining 2 go to the $20 hour. The ramp link (limit 5, from a turbine flow of 4) is kept.
    prices, release = np.r_[10, 20, np.full(46, 1.0)], np.r_[4, np.zeros(23), 4, np.zeros(23)]
    both = {0: 1, 1: 1}
    plan, ramp_waived = plan_window(tiny_plant(f_ramp=5), prices, np.zeros(48), 6, 0, release, both, [], {}, prev_q=4)
    results += [check("hierarchy release held", [plan["z"][0], plan["z"][1]], [1, 0]), check("hierarchy q", plan["q"][:2], [4, 2]),
                check("hierarchy ramp link kept", int(ramp_waived), 0)]

    # 6d. The same with the turbines at 5 in the hour before and a ramp limit of 1: stepping down 4, 3, 2, 1
    #     needs 10 units, so the link is waived (the release can then be spilled), and the first day's
    #     release is still held: the ramp gives way before a release does.
    plan, ramp_waived = plan_window(tiny_plant(f_ramp=1), prices, np.zeros(48), 6, 0, release, both, [], {}, prev_q=5)
    results += [check("hierarchy ramp link waived", int(ramp_waived), 1),
                check("hierarchy release still held", [plan["z"][0], plan["z"][1]], [1, 0]),
                check("hierarchy release met", plan["q"][0] + plan["s"][0], 4)]

    # 6e. A release day to choose: the two days owe one release between them, and the release hour is
    #     worth $1 on the first day and $15 on the second; the $20 hour is the first day's second.
    #     On the first day: 4 × 1 + 2 × 20 = 44. On the second: 4 × 15 + 2 × 20 = 100, so it is chosen.
    prices = np.r_[1, 20, np.full(22, 1.0), 15, np.full(23, 1.0)]
    r = solve_window(tiny_plant(), prices, np.zeros(48), 6, 0, release, announced={}, owed=[([0, 1], 1, 0)])
    results += [check("chosen release day", [r["z"][0], r["z"][1]], [0, 1]), check("chosen release obj", r["obj"], 100),
                check("chosen release q", r["q"][[1, 24]], [2, 4])]

    # 6f. The same with the first day's release already announced: 44. And with one more release day in
    #     the week after the window, which can hold the release: none is made now, and the water is
    #     sold at $20 and $15, 5 × 20 + 1 × 15 = 115.
    r = solve_window(tiny_plant(), prices, np.zeros(48), 6, 0, release, announced={0: 1, 1: 0})
    results += [check("announced release obj", r["obj"], 44)]
    r = solve_window(tiny_plant(), prices, np.zeros(48), 6, 0, release, announced={}, owed=[([0, 1], 1, 1)])
    results += [check("release left for later", [r["z"][0], r["z"][1]], [0, 0]), check("release left for later obj", r["obj"], 115)]

    # 6g. Rule hierarchy with both days' releases owed and neither announced: 8 units are needed and 6
    #     are there, so what is owed on open days gives way, and the plan is free to make none.
    plan, _ = plan_window(tiny_plant(), prices, np.zeros(48), 6, 0, release, {}, [([0, 1], 2, 0)], {}, prev_q=None)
    results += [check("hierarchy owed release gives way obj", plan["obj"], 115)]

    # 6h. What weeks owe, one release each among Saturday and Sunday (8 and 9 June 2024, then 15 and 16).
    #     A window of Monday 3 to Sunday 9 with nothing announced: days 5 and 6 are open and owe 1.
    #     A window of Sunday 9 to Saturday 15, Saturday the 8th announced but not delivered: Sunday
    #     makes it up (announced 1); the next week has Saturday here and Sunday after, so owes (1, 1).
    #     The same with the 8th delivered: Sunday has no release.
    weekend = pd.DatetimeIndex(["2024-06-08", "2024-06-09", "2024-06-15", "2024-06-16"])
    weeks = week_start(weekend)
    one_a_week = pd.Series(1, index=weeks.unique())
    z, owed = owed_releases(pd.date_range("2024-06-03", periods=7), weekend, weeks, one_a_week, {}, set())
    results += [check("owed, week open: none announced", len(z), 0), check("owed, week open", [*owed[0][0], *owed[0][1:]], [5, 6, 1, 0])]
    z, owed = owed_releases(pd.date_range("2024-06-09", periods=7), weekend, weeks, one_a_week, {weekend[0]: 1}, set())
    results += [check("owed, make-up", z[0], 1), check("owed, next week", [*owed[0][0], *owed[0][1:]], [6, 1, 1])]
    z, owed = owed_releases(pd.date_range("2024-06-09", periods=7), weekend, weeks, one_a_week, {weekend[0]: 1}, {weekend[0]})
    results += [check("owed, delivered", z[0], 0)]

    # 6i. ψ, for a period that runs past the window: the second day's release costs 115 − 100 = 15 and one
    #     more release day waits after the window (6f made none). With ψ = 20 on each day the release
    #     is worth making now on the second day, 100 + 20 = 120; with ψ = 10 it is left for later.
    r = solve_window(tiny_plant(), prices, np.zeros(48), 6, 0, release, announced={}, owed=[([0, 1], 1, 1)], psi={0: 20, 1: 20})
    results += [check("psi above the cost", [r["z"][0], r["z"][1]], [0, 1]), check("psi above the cost obj", r["obj"], 120)]
    r = solve_window(tiny_plant(), prices, np.zeros(48), 6, 0, release, announced={}, owed=[([0, 1], 1, 1)], psi={0: 10, 1: 10})
    results += [check("psi below the cost", [r["z"][0], r["z"][1]], [0, 0])]

    # 6j. Periods of two weeks in a season that starts on Thursday 30 May: its week starts Monday 27 May,
    #     so 8 June is in the period of 27 May and 15 June in that of 10 June. A period of one week
    #     is the week itself, and of 0 weeks the whole season, from 27 May.
    season = {"recreation": {"season": ["05-30", "10-13"]}}
    starts = period_start(season, weekend, 2)
    results += [check("two-week periods", [starts[0].day, starts[0].month, starts[2].day, starts[2].month], [27, 5, 10, 6]),
                check("one-week periods are weeks", int((period_start(season, weekend, 1) == weeks).all()), 1),
                check("the season as one period", [d.day for d in period_start(season, weekend, 0)], [27, 27, 27, 27])]

    # 6j2. What a period owes. One a week: 1 in each of the two weeks. Four every four weeks: the block of
    #      27 May holds all four days here and owes 4 × 4 / 8 = 2. Twenty a season, in a run that holds only
    #      the last three weekend days of the 2018 season, 6, 7 and 13 October, of its 39: 20 × 3 / 39,
    #      rounded up, 2. With no number to pick, every release day: 4.
    tail = pd.DatetimeIndex(["2018-10-06", "2018-10-07", "2018-10-13"])
    results += [check("quota, one a week", period_quotas(season, weekend, weeks, 1, 1), [1, 1]),
                check("quota, a block cut short", period_quotas(season, weekend, period_start(season, weekend, 4), 4, 4), [2]),
                check("quota, a season cut short", period_quotas(season, tail, period_start(season, tail, 0), 20, 0), [2]),
                check("quota, a calendar", period_quotas(season, weekend, period_start(season, weekend, 0), None, 0), [4])]

    # 6k. ψ from the other years' release costs between two days of the year (or within 7 days of them).
    #     2023 holds 0, 100, 200, 300 and one in September, out of range; 2024, the year itself, is
    #     left out. One release still to place over four days: the cost below which a quarter fall,
    #     75; all four needed: the dearest, 300; the mean rule: 150.
    costs = pd.Series([0.0, 100, 200, 300, 999, 5], index=pd.DatetimeIndex(["2023-06-10", "2023-06-11", "2023-06-17", "2023-06-18",
                                                                           "2023-09-02", "2024-06-08"]))
    first, last = pd.Timestamp("2024-06-08"), pd.Timestamp("2024-06-16")
    results += [check("psi, ratio rule", [release_value(costs, first, last, 0.25, "ratio"), release_value(costs, first, last, 1, "ratio")], [75, 300]),
                check("psi, mean rule", release_value(costs, first, last, 0.25, "mean"), 150)]

    # 7. Water balance holds in every hour of a solve.
    r = solve_window(tiny_plant(), [10, 20], [3, 1], v0=5, mu=12)
    v_prev = np.r_[5, r["v"][:-1]]
    results += [check("balance residual", r["v"] - (v_prev + np.array([3, 1]) - r["q"] - r["s"]), [0, 0])]

    # 8. Real-time step, too full: plan q = 0, pond at 9, actual inflow 4/h.
    #    Hour 1 would reach 13 -> run 3 through turbines; hour 2 inflow 4 -> 4 through turbines.
    a = realize_day(tiny_plant(), [0, 0], [0, 0], [4, 4], v0=9)
    results += [check("realize full q", a["q"], [3, 4]), check("realize full v", a["v"], [10, 10])]

    # 9. Real-time step, too empty: plan q = 5, pond at 3, actual inflow 0, f_min 0.
    #    Hour 1 can only release 3; hour 2 releases 0.
    a = realize_day(tiny_plant(), [5, 5], [0, 0], [0, 0], v0=3)
    results += [check("realize empty q", a["q"], [3, 0]), check("realize empty v", a["v"], [0, 0])]

    # 10. Real-time step, minimum flow: the plan releases 1 (its floor on a forecast inflow of 1),
    #     but actual inflow is 3 and f_min 2, so the floor is min(2, 3) = 2. Pond 5 -> 6 -> 7.
    a = realize_day(tiny_plant(f_min=2), [1, 1], [0, 0], [3, 3], v0=5)
    results += [check("realize min flow q", a["q"], [2, 2]), check("realize min flow v", a["v"], [6, 7])]

    # 10b. Real-time step, a planned spill the pond has room for: the plan empties 4 units by spill in
    #      hour 1 (worth the same to it as holding them when it expects to spill later anyway). Pond
    #      at 6 of 10, inflow 5/h, q = 5: everything fits, so nothing spills and no hour is forced.
    a = realize_day(tiny_plant(), [5, 5], [4, 0], [5, 5], v0=6)
    results += [check("realize spill with room s", a["s"], [0, 0]), check("realize spill with room v", a["v"], [6, 6]),
                check("realize spill with room forced hours", a["forced"].sum(), 0)]

    # 10c. Real-time step, less water than the plan expected: pond full, q = 5, and the plan spills
    #      3/h on a forecast of 8. Inflow is 6, so only 1/h does not fit: s = [1, 1], pond stays full.
    a = realize_day(tiny_plant(), [5, 5], [3, 3], [6, 6], v0=10)
    results += [check("realize spill excess s", a["s"], [1, 1]), check("realize spill excess v", a["v"], [10, 10])]

    # 10d. Real-time step, a spill the minimum flow needs is kept: f_min 2, the plan meets it by
    #      spill with the turbines off, inflow 3, pond at 5 with room. s = [2, 2], pond 5 -> 6 -> 7.
    a = realize_day(tiny_plant(f_min=2), [0, 0], [2, 2], [3, 3], v0=5)
    results += [check("realize spill for min flow s", a["s"], [2, 2]), check("realize spill for min flow v", a["v"], [6, 7])]

    # 10e. Real-time step with no pond (run-of-river): the turbines pass the inflow whatever the
    #      schedule, up to their capacity of 5, and the rest spills. Plan q = 2 every hour, inflow
    #      4, 1, 8 -> q = [4, 1, 5], s = [0, 0, 3].
    a = realize_day(tiny_plant(v_max=0.0), [2, 2, 2], [0, 0, 0], [4, 1, 8], v0=0)
    results += [check("realize no pond q", a["q"], [4, 1, 5]), check("realize no pond s", a["s"], [0, 0, 3])]

    # 11. Two-settlement revenue: schedule [0, 5] at day-ahead prices [10, 20], actual [3, 4] at
    #     real-time prices [4, 30]. Hour 1: nothing sold ahead, 3 extra at 4 = 12. Hour 2: 5 sold
    #     ahead at 20 = 100, 1 bought back at 30 -> 70.
    revenue = two_settlement_revenue(tiny_plant(), np.array([10, 20]), np.array([4, 30]), np.array([0, 5]), np.array([3, 4]))
    results += [check("two-settlement revenue", revenue, [12, 70])]

    # 12. Projected start, schedule fixed 2 hours before the day: the day before plans q = 1 every hour
    #     and its pond sat at 5. From there the last two hours are forecast at inflow 4:
    #     5 + 4 - 1 = 8, then 8 + 4 - 1 = 11 > 10, so the turbines take 1 more -> pond 10, turbine flow 2.
    day_before = {"v0": 5.0, "v": np.full(24, 5.0), "q_plan": np.ones(24), "s_plan": np.zeros(24), "release_flow": np.zeros(24)}
    results += [check("projected start", projected_start(tiny_plant(), day_before, np.array([4.0, 4.0]), lead_h=2), [10, 2])]

    # 13. Persistence on a gauge 2 h upstream, beside one at the dam, both forecast. The upstream
    #     component rises by 1 an hour (its value is the hour number), the other holds 10. Forecast
    #     made at hour 30 for 4 hours: hours 30 and 31 were already read upstream (30, 31); after them
    #     the mean of the latest 24 readings, arrivals 8..31 = 19.5. With the 10: [40, 41, 29.5, 29.5].
    hours = pd.date_range("2024-01-01", periods=40, freq="h")
    flows = pd.DataFrame({"upstream": np.arange(40.0), "local": 10.0}, index=hours)
    two_rivers = {"inflow": {"components": [{"name": "upstream", "lag_h": 2, "forecast": True},
                                            {"name": "local", "lag_h": 0, "forecast": True}]}}
    results += [check("persistence upstream gauge", inflow_forecast(two_rivers, flows, hours[30], 4, "persistence"),
                      [40, 41, 29.5, 29.5])]

    # 13b. The same forecast with half its error: the hours already read are unchanged, and the two
    #      after them sit halfway between the 19.5 and the arrivals 32 and 33, at 25.75 and 26.25.
    #      With the 10: [40, 41, 35.75, 36.25]. With none of its error it is the arrivals.
    results += [check("persistence with half its error",
                      inflow_forecast(two_rivers, flows, hours[30], 4, "persistence", error_scale=0.5), [40, 41, 35.75, 36.25])]
    results += [check("persistence with none of its error",
                      inflow_forecast(two_rivers, flows, hours[30], 4, "persistence", error_scale=0.0), [40, 41, 42, 43])]

    # 14. The same forecast covering 3 hours of the 4: after them the upstream component is its seasonal
    #     mean of 5 and the local one its 7, so the last hour is 12 whatever the method: [40, 41, 29.5, 12].
    seasonal = pd.DataFrame({"upstream": 5.0, "local": 7.0}, index=hours)
    results += [check("persistence, then seasonal means",
                      inflow_forecast(two_rivers, flows, hours[30], 4, "persistence", 3, None, seasonal), [40, 41, 29.5, 12])]

    # 14b. The local component known, not forecast, and for 2 hours only: 10, 10, then its seasonal 7.
    #      The upstream forecast covers all 4 hours (30, 31, 19.5, 19.5): [40, 41, 26.5, 26.5].
    known_local = {"inflow": {"components": [{"name": "upstream", "lag_h": 2, "forecast": True},
                                             {"name": "local", "lag_h": 0, "forecast": False}]}}
    results += [check("known for 2 hours, then its seasonal mean",
                      inflow_forecast(known_local, flows, hours[30], 4, "persistence", 4, 2, seasonal), [40, 41, 26.5, 26.5])]

    # 14c. Only the local component named as forecast, whatever the config marks: the upstream one is
    #      then known, its arrivals 30, 31, 32, 33, and the local one persists at 10: [40, 41, 42, 43].
    results += [check("forecast components named",
                      inflow_forecast(two_rivers, flows, hours[30], 4, "persistence", components=["local"]), [40, 41, 42, 43])]

    # 14d. Prices known for 2 hours of 4, then the past mean of 25: [10, 20, 25, 25].
    results += [check("prices known, then the past mean", planning_prices([10, 20, 30, 40], 2, 25), [10, 20, 25, 25])]

    # 14e. A plan on those prices: 10 units of water, turbine 5, water left worth 25 (the same past
    #      mean). Hours 1 and 2 pay less than 25, so nothing runs there; hours 3 and 4 pay exactly
    #      25, a tie with holding, so only the objective is fixed: 10 × 25 = 250.
    r = solve_window(tiny_plant(), planning_prices([10, 20, 30, 40], 2, 25), [0, 0, 0, 0], v0=10, mu=25)
    results += [check("tail at the past mean q", r["q"][:2], [0, 0]), check("tail at the past mean obj", r["obj"], 250)]

    # 15. Seasonal mean from other water years only: a river at 10 through water year 2001 and 20 through
    #     2002. A day in 2001 sees 2002's 20, a day in 2002 sees 10, and a day in 2003 sees both: 15.
    days = pd.date_range("2000-10-01", "2002-09-30", freq="D")
    river = pd.DataFrame({"river": np.where(days < "2001-10-01", 10.0, 20.0)}, index=days)
    asked = pd.DatetimeIndex(["2001-03-10", "2002-03-10", "2003-03-10"])
    results += [check("seasonal mean leaves out its own water year", seasonal_mean(river, asked)["river"], [20, 10, 15])]

    # 16. NWM on a gauge 2 h upstream whose flow counts double (scale 2), forecast at 10:00 EST (15Z) for
    #     4 hours. The cycle in hand is 06Z; it has a value every 3 h: 6, 9 and 18 m³/s at leads 6, 9
    #     and 12, in a straight line between them. Hours 34 and 35 were already read upstream. After them
    #     comes the water passing the gauge from 10:00: leads 9 to 10 (9 to 12, mean 10.5) and 10 to 11
    #     (12 to 15, mean 13.5), doubled: [34, 35, 21 c, 27 c] with c the cfs in a m³/s.
    hours = pd.date_range("2024-01-01", periods=60, freq="h")
    flows = pd.DataFrame({"upstream": np.arange(60.0)}, index=hours)
    river = {"inflow": {"components": [{"name": "upstream", "lag_h": 2, "scale": 2.0, "forecast": True, "nwm_feature_id": 1}]}}
    cycles = pd.MultiIndex.from_tuples([(1, pd.Timestamp("2024-01-02 06:00")), (2, pd.Timestamp("2024-01-02 00:00")),
                                        (2, pd.Timestamp("2024-01-02 06:00"))], names=["feature_id", "cycle_utc"])
    stored = pd.DataFrame(np.nan, index=cycles, columns=range(1, 19))
    stored.loc[cycles[0], [6, 9, 12]] = [6.0, 9.0, 18.0]
    stored.loc[cycles[1], :] = np.arange(1.0, 19.0)  # reach 2: the 00Z cycle rises by 1 an hour; the archive lacks 06Z
    stored.insert(0, "version", ["v3.0", "v3.0", None])
    forecasts.nwm.load_nwm = lambda: stored  # a toy table in place of the downloaded one
    c = CFS_PER_CMS
    results += [check("NWM upstream gauge, between 3-hourly leads", inflow_forecast(river, flows, hours[34], 4, "nwm"),
                      [34, 35, 21 * c, 27 * c])]

    # 16b. The same, shifted to the gauge: in the hour before 10:00 NWM has leads 8 to 9 (8 to 9, mean 8.5),
    #      doubled 17 c, where the gauge read 35 (the arrival of hour 35). Every forecast hour moves by
    #      35 - 17 c: [34, 35, 35 + 4 c, 35 + 10 c].
    results += [check("NWM shifted to the latest reading", inflow_forecast(river, flows, hours[34], 4, "nwm-shifted"),
                      [34, 35, 35 + 4 * c, 35 + 10 * c])]

    # 17. Past its last lead a cycle's last value is held: over 5 hours from 10:00, leads 9 to 14 are
    #     9, 12, 15, 18, 18, 18. Where the archive lacks the latest cycle the one before stands in: at
    #     10:00 reach 2 is at leads 15 and 16 of the 00Z cycle, 15.5 and 16.5.
    results += [check("NWM held past its last lead", nwm_hourly(1, hours[34], 5), np.array([10.5, 13.5, 16.5, 18, 18]) * c),
                check("NWM from the cycle before", nwm_hourly(2, hours[34], 2), [15.5 * c, 16.5 * c])]

    # 18. A forecast that covers fewer hours than the gauge's travel time: the hour asked for was read upstream.
    results += [check("covered hours all read upstream", inflow_forecast(river, flows, hours[34], 1, "persistence"), [34])]

    print(f"\n\t{sum(results)}/{len(results)} checks passed")
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
