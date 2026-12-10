"""A run's results: its table of cases, their daily totals, and the scoring that compares them.

A case is one simulation, identified by its SETTINGS. A run is a named set of cases in results/:
one row per case, and one row per case and day.
"""

import time

import numpy as np
import pandas as pd

from hydro.forecasts import NWM_FORECASTS, nwm_versions, running_errors
from hydro.inputs import day_kinds, forecast_columns, storm_windows, water_year
from hydro.plant import CFS_H_PER_AF
from hydro.settings import MISSED_RELEASE_USD
from hydro.releases import period_quotas, period_start, release_schedule
from hydro.simulate import RELEASE_TOL, WHOLE_PERIOD, run_rolling, run_whole_period, water_value

# The columns that identify a case in a results table.
SETTINGS = ["plant", "start", "end", "forecast", "error_scale", "window_days", "forecast_days", "known_days", "price_days",
            "forecast_components", "release_on", "release_cfs", "release_start_h", "release_length_h", "release_pick",
            "release_period_weeks", "release_notice_days", "release_psi", "mu_scale",
            "storm_scale", "spring_storm_scale", "storage_days", "lead_h", "settlement"]
# What a case shares with the perfect-foresight case it is measured against: every setting but its
# forecast and that forecast's error.
SHARED = [c for c in SETTINGS if c not in ("forecast", "error_scale")]
RELEASE = [c for c in SETTINGS if c.startswith("release_")]  # the settings that describe a case's releases
DAYS_OF_WEEK = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
SEASONS = dict(zip([12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], ["Dec-Feb"] * 3 + ["Mar-May"] * 3 + ["Jun-Aug"] * 3 + ["Sep-Nov"] * 3))


def case_settings(plant, start, end, forecast, error_scale, window_days, forecast_days, known_days, price_days,
                  forecast_components, release_on, release_cfs, release_start_h, release_length_h, release_pick,
                  release_period_weeks, release_notice_days, release_psi, mu_scale, lead_h, settlement):
    """A case as the results tables identify it: one value per column of SETTINGS.

    Settings that name the same case are stored the same way:
        price_days            the whole window where None
        forecast_components   names joined by "+", in the config's order; those the plant config
                              marks where None
        error_scale           1 for perfect foresight and the whole-period LP, which have no error
        release_on            days of the week joined by "+", in the week's order, or "none"
        release_cfs, release_start_h, release_length_h
                              the plant's own where None; 0 in a case with no releases
        release_pick          0 where None: there is nothing to choose, so the period and the
                              notice are 0 and release_psi is "none"
        release_period_weeks  0 is the whole season
    """
    names = [c["name"] for c in plant["inflow"]["components"]]
    chosen = forecast_columns(plant) if forecast_components is None else forecast_components.split("+")
    if set(chosen) - set(names):
        raise ValueError(f"unknown inflow components {sorted(set(chosen) - set(names))}; the plant has {names}")
    if forecast in NWM_FORECASTS and (plant["model"]["storm_scale"], plant["model"]["spring_storm_scale"]) != (1, 1):
        raise ValueError("NWM forecasts are of the observed river, not of one with its storms scaled")
    release_days = [] if release_on == "none" else release_on.split("+")
    if set(release_days) - set(DAYS_OF_WEEK):
        raise ValueError(f"unknown days of the week {sorted(set(release_days) - set(DAYS_OF_WEEK))}; use {DAYS_OF_WEEK} or none")
    if not release_days:
        release_cfs, release_start_h, release_length_h = 0.0, 0, 0
    else:
        if "recreation" not in plant:
            raise ValueError(f"the config of {plant['name']} describes no recreational release")
        own_start_h, own_end_h = plant["recreation"]["hours"]
        release_cfs = float(plant["recreation"]["flow_cfs"] if release_cfs is None else release_cfs)
        release_start_h = own_start_h if release_start_h is None else release_start_h
        release_length_h = own_end_h - own_start_h if release_length_h is None else release_length_h
        if release_cfs <= 0 or release_start_h < 0 or release_length_h < 1 or release_start_h + release_length_h > 24:
            raise ValueError("a release holds a flow above zero for whole hours within one day")
    if release_pick is None or not release_days:
        release_pick, release_period_weeks, release_notice_days, release_psi = 0, 0, 0, "none"
    else:
        if forecast == WHOLE_PERIOD:
            raise ValueError("the whole-period LP takes a release calendar, not release days to choose")
        if release_pick < 1 or release_period_weeks < 0 or not 0 <= release_notice_days < window_days:
            raise ValueError("a period owes at least one release, announced while its day is in the window")
    return {
        "plant": plant["name"],
        "start": str(pd.Timestamp(start).date()),
        "end": str(pd.Timestamp(end).date()),
        "forecast": forecast,
        "error_scale": 1.0 if forecast in ("perfect", WHOLE_PERIOD) else error_scale,
        "window_days": window_days,
        "forecast_days": forecast_days,
        "known_days": known_days,
        "price_days": window_days if price_days is None else price_days,
        "forecast_components": "+".join(n for n in names if n in chosen),
        "release_on": "+".join(d for d in DAYS_OF_WEEK if d in release_days) or "none",
        "release_cfs": release_cfs,
        "release_start_h": release_start_h,
        "release_length_h": release_length_h,
        "release_pick": release_pick,
        "release_period_weeks": release_period_weeks,
        "release_notice_days": release_notice_days,
        "release_psi": release_psi,
        "mu_scale": mu_scale,
        "storm_scale": plant["model"]["storm_scale"],
        "spring_storm_scale": plant["model"]["spring_storm_scale"],
        "storage_days": plant["model"]["storage_days"],
        "lead_h": lead_h,
        "settlement": settlement,
    }


def run_case(plant, inputs, case):
    """Simulate one case, given by its case_settings on the plant they were made for, and summarize
    it. A WHOLE_PERIOD case is one LP over the period; its other settings only name the rolling
    cases it stands beside.

    Outputs: (row, daily, hourly). daily is the hourly table's daily_totals. row holds the case's
             settings, its period_metrics and:
                 releases_owed       what its periods owe
                 releases_due        days with a release announced
                 releases_short      those on which some hour fell short of the flow
                 releases_cancelled  those whose own day's plan gave the release up
                 releases_missed     those owed and not delivered in full
                 ramp_waived_days    days whose plan gave up its ramp link
                 solves, solve_ms    its solves and their mean time
                 wall_s              the time the whole case took
    """
    t_start = time.time()
    release_days = [] if case["release_on"] == "none" else case["release_on"].split("+")
    release_flow = release_schedule(plant, inputs.index, release_days, case["release_cfs"], case["release_start_h"],
                                    case["release_length_h"])
    if case["forecast"] == WHOLE_PERIOD:
        hourly, log = run_whole_period(plant, inputs, case["start"], case["end"], release_flow)
    else:
        hourly, log = run_rolling(plant, inputs, case["start"], case["end"], case["forecast"], case["window_days"],
                                  case["forecast_days"], case["known_days"], case["price_days"],
                                  case["forecast_components"].split("+"), release_flow, case["release_pick"] or None,
                                  case["release_period_weeks"], case["release_notice_days"], case["release_psi"], case["mu_scale"],
                                  case["lead_h"], case["settlement"], case["error_scale"])
    daily = daily_totals(hourly, log)
    row = {
        **case,
        **period_metrics(plant, inputs, daily),
        "releases_owed": releases_owed(plant, release_flow.loc[case["start"]: pd.Timestamp(case["end"]) + pd.Timedelta(hours=23)],
                                       case["release_pick"] or None, case["release_period_weeks"]),
        "releases_due": int((hourly["release_flow"] > 0).resample("D").max().sum()),
        "releases_short": int((daily["release_short_h"] > 0).sum()),
        "releases_cancelled": int(log["release_cancelled"].sum()),
        "ramp_waived_days": int(log["ramp_waived"].sum()),
        "solves": len(log),
        "solve_ms": 1000 * log["solve_time"].mean(),
        "wall_s": time.time() - t_start,
    }
    row["releases_missed"] = row["releases_owed"] - row["releases_due"] + row["releases_short"]
    return row, daily, hourly


def releases_owed(plant, release_flow, pick, period_weeks):
    """Releases the periods of an hourly release flow owe: the sum of their period_quotas."""
    by_day = (release_flow > 0).resample("D").max()
    release_days = by_day.index[by_day]
    if not len(release_days):
        return 0
    return int(period_quotas(plant, release_days, period_start(plant, release_days, period_weeks), pick, period_weeks).sum())


def read_cases(path):
    """A run's table of cases."""
    return pd.read_csv(path, index_col="case")


def loss_vs_perfect(table):
    """Add each case's loss against the perfect-foresight case that shares its SHARED settings (NaN
    where there is none):
        loss_usd, loss_pct  storage-adjusted revenue below that case's. A WHOLE_PERIOD case's is
                            negative: what rolling perfect foresight falls short of it
        missed_usd          the releases it misses beyond that case's, a release owed and not
                            delivered in full, at MISSED_RELEASE_USD each
    """
    perfect = table[table["forecast"] == "perfect"].set_index(SHARED)
    out = table.drop(columns=["loss_usd", "loss_pct", "missed_usd"], errors="ignore")
    paired = pd.MultiIndex.from_frame(out[SHARED])
    reference = perfect["adj_revenue"].reindex(paired).to_numpy()
    out["loss_usd"] = reference - out["adj_revenue"]
    out["loss_pct"] = 100 * out["loss_usd"] / reference
    out["missed_usd"] = MISSED_RELEASE_USD * (out["releases_missed"] - perfect["releases_missed"].reindex(paired).to_numpy())
    return out


def release_costs(table):
    """Add what each case's releases cost:
        release_cost_usd    the storage-adjusted revenue of the case with no releases that shares
                            its other settings, less its own (NaN where there is none)
        releases_delivered  those owed and not missed
        release_usd_each    the cost over them
    """
    others = [c for c in SETTINGS if c not in RELEASE]
    none = table[table["release_on"] == "none"].set_index(others)["adj_revenue"]
    out = table.copy()
    out["release_cost_usd"] = none.reindex(pd.MultiIndex.from_frame(out[others])).to_numpy() - out["adj_revenue"]
    out["releases_delivered"] = out["releases_owed"] - out["releases_missed"]
    out["release_usd_each"] = out["release_cost_usd"] / out["releases_delivered"].where(out["releases_delivered"] > 0)
    return out


def daily_totals(hourly, log):
    """One row per simulated day, enough to score a case and to split its result by day.

    revenue ($); q, s and off_plan, the turbine flow, the spill and the turbine flow away from the
    schedule in either direction (cfs·h); v, the storage at the end of the day (cfs·h); forced_h
    and release_short_h (hours). Of the plan solved for the day, from the run's log: mu ($/cfs·h),
    plan_obj, its objective, and plan_end_value, the part of it that is water left at the end of
    the window ($).
    """
    by_day = hourly.resample("D")
    daily = pd.DataFrame({
        "revenue": by_day["revenue"].sum(),
        "q": by_day["q"].sum(),
        "s": by_day["s"].sum(),
        "off_plan": (hourly["q"] - hourly["q_plan"]).abs().resample("D").sum(),
        "v": by_day["v"].last(),
        "forced_h": by_day["forced"].sum(),
        "release_short_h": (hourly["release_short"] > RELEASE_TOL).resample("D").sum(),
    })
    plans = log.set_index(pd.DatetimeIndex(log["day"]))
    daily["mu"], daily["plan_obj"], daily["plan_end_value"] = plans["mu"], plans["obj"], plans["mu"] * plans["v_end_plan"]
    daily.index.name = "day"
    return daily


def stored_water_value(plant, inputs, daily):
    """Value ($) of each day's change in stored water, for splitting a result by day. Each water
    year's days are valued at the μ just after its last simulated day, close to what its water
    sold for: one μ for a whole run would move a loss between days in years priced far from it."""
    years = pd.Series(water_year(daily.index), index=daily.index)
    mu = years.map({year: water_value(plant, inputs, days[-1] + pd.Timedelta(days=1))
                    for year, days in years.groupby(years).groups.items()})
    v_begin = daily["v"].shift(1, fill_value=plant["model"]["v_start"])
    return mu * (daily["v"] - v_begin)


def daily_adjusted_revenue(plant, inputs, daily):
    """Revenue by day plus the value of the day's change in stored water. The days sum to within
    about 1% of period_metrics' adj_revenue, which values only the water left at the very end."""
    return daily["revenue"] + stored_water_value(plant, inputs, daily)


def period_metrics(plant, inputs, daily):
    """Totals for a simulated period, from its daily_totals.

    adj_revenue = revenue + μ × (end storage − start storage), with μ from the year of prices up to
    the period's end, so cases that end with more or less water are compared fairly.
    plan_end_value_pct is the water left at the end of the plans as a share of their objectives.
    """
    mu_end = water_value(plant, inputs, daily.index[-1] + pd.Timedelta(days=1))
    storage_value = mu_end * (daily["v"].iloc[-1] - plant["model"]["v_start"])
    return {
        "revenue": daily["revenue"].sum(),
        "storage_change_value": storage_value,
        "adj_revenue": daily["revenue"].sum() + storage_value,
        "spill_af": daily["s"].sum() / CFS_H_PER_AF,
        "forced_h": int(daily["forced_h"].sum()),
        "release_short_h": int(daily["release_short_h"].sum()),
        "plan_end_value_pct": 100 * daily["plan_end_value"].sum() / daily["plan_obj"].sum(),
    }


def add_rows(path, case, rows):
    """Append one case's rows to a table of the run, written the first time with its header."""
    pd.concat({case: rows}, names=["case"]).to_csv(path, mode="a", header=not path.exists())


def loss_by_day(plant, inputs, perfect, other):
    """Perfect foresight beside another case, by day, from their daily tables: perfect_usd, the
    storage-adjusted revenue under perfect foresight; loss_usd, the other case's shortfall from
    it; extra_spill_af; and the other case's forced_h."""
    perfect_usd = daily_adjusted_revenue(plant, inputs, perfect)
    by_day = pd.DataFrame({"perfect_usd": perfect_usd, "loss_usd": perfect_usd - daily_adjusted_revenue(plant, inputs, other)})
    by_day["extra_spill_af"] = (other["s"] - perfect["s"]) / CFS_H_PER_AF
    by_day["forced_h"] = other["forced_h"]
    return by_day


def paired_cases(cases):
    """Every case of a run that has a perfect-foresight case with the same SHARED settings, beside
    it: (the case, its row, the perfect-foresight case)."""
    perfect = {tuple(row): case for case, row in cases.loc[cases["forecast"] == "perfect", SHARED].iterrows()}
    for case, settings in cases[~cases["forecast"].isin(["perfect", WHOLE_PERIOD])].iterrows():
        if tuple(settings[SHARED]) in perfect:
            yield case, settings, perfect[tuple(settings[SHARED])]


def segment_losses(cases, plants, inputs, daily):
    """Loss against perfect foresight for each of paired_cases: one row per case and segment.

    The splits are the whole period ("all"), water_year, day_kind, season, storm (storm windows
    and the other days) and period (the same, with spring's storm windows apart from the rest of
    the year's). A run with an NWM case is also split by nwm_version, the model behind the
    forecast in hand when each day's schedule was fixed, for every case whose schedules are fixed
    as far ahead as an NWM case's. loss_share_pct is the segment's part of its case's loss.
    """
    nwm_leads = set(cases.loc[cases["forecast"].isin(NWM_FORECASTS), "lead_h"])  # NWM is stored for schedules fixed this far ahead
    kinds = day_kinds(plants[cases.index[0]], inputs)  # pond size does not enter
    rows = []
    for case, settings, perfect in paired_cases(cases):
        by_day = loss_by_day(plants[case], inputs, daily.loc[perfect], daily.loc[case])
        days = by_day.index
        day_kind, season = kinds.reindex(days).to_numpy(), days.month.map(SEASONS)
        in_storm = day_kind != "other days"
        by_season = np.where(season == "Mar-May", "storms Mar-May", "storms Jun-Feb")  # spring's are melt surges
        splits = {"all": "all", "water_year": water_year(days).astype(str), "day_kind": day_kind, "season": season,
                  "storm": np.where(in_storm, "storm windows", "other days"),
                  "period": np.where(in_storm, by_season, "other days")}
        if settings["lead_h"] in nwm_leads:
            splits["nwm_version"] = nwm_versions(plants[case], days - pd.Timedelta(hours=settings["lead_h"]))
        for split, labels in splits.items():
            for segment, part in by_day.groupby(pd.Series(labels, index=days)):
                rows.append({**settings[SETTINGS], "split": split, "segment": segment, "days": len(part), **part.sum(),
                             "forced_h": int(part["forced_h"].sum()),
                             "loss_share_pct": 100 * part["loss_usd"].sum() / by_day["loss_usd"].sum()})
    table = pd.DataFrame(rows)
    table.insert(table.columns.get_loc("loss_usd") + 1, "loss_pct", 100 * table["loss_usd"] / table["perfect_usd"])
    return table


def mean_around(by_day, days, before, after):
    """The mean of a table by day around each of `days`: for each day counted from `before` days
    before it to `after` days after, the mean over those of `days` whose whole span the table holds.

    Outputs: (one row per day counted, 0 being the day itself; how many of `days` it is the mean of)
    """
    one_day = pd.Timedelta(days=1)
    held = days[(days - before * one_day >= by_day.index[0]) & (days + after * one_day <= by_day.index[-1])]
    around = pd.DataFrame({k: by_day.shift(-k).loc[held].mean() for k in range(-before, after + 1)}).T
    around.index.name = "day"
    return around, len(held)


def storm_losses(cases, plants, inputs, daily):
    """Loss against perfect foresight by storm window for each of paired_cases: one row per case and
    window that the case's period touches.

    A row holds the window as storm_windows describes it, the season of its day of highest natural
    inflow, and its part of loss_by_day. error_days is the largest of the case's running_errors on
    the window's days, in days of mean inflow, the unit of storage_days. loss_share_pct is the
    window's part of its case's loss.
    """
    windows, window = storm_windows(plants[cases.index[0]], inputs)  # pond size does not enter
    windows.insert(windows.columns.get_loc("peak_day"), "season", windows["peak_day"].dt.month.map(SEASONS))
    tables, errors = [], {}
    for case, settings, perfect in paired_cases(cases):
        by_day = loss_by_day(plants[case], inputs, daily.loc[perfect], daily.loc[case])
        in_window = window.reindex(by_day.index)
        made = settings["forecast"], settings["lead_h"], settings["forecast_components"], settings["error_scale"]
        if made not in errors:  # pond size does not enter
            errors[made] = running_errors(plants[case], inputs, by_day.index, made[0], made[1], made[2].split("+"), made[3])
        error_days = errors[made].groupby(in_window).max() / (24 * plants[case]["model"]["mean_inflow_cfs"])
        sums = by_day.groupby(in_window).sum().assign(error_days=error_days)
        table = windows.drop(columns="peak_day").join(sums, how="inner").reset_index()
        table.insert(table.columns.get_loc("loss_usd") + 1, "loss_pct", 100 * table["loss_usd"] / table["perfect_usd"])
        table["loss_share_pct"] = 100 * table["loss_usd"] / by_day["loss_usd"].sum()
        tables.append(pd.DataFrame([settings[SETTINGS]] * len(table)).reset_index(drop=True).join(table))
    return pd.concat(tables, ignore_index=True).astype({"forced_h": int})
