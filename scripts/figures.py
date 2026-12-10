"""Draw a figure or build a table from a run in results/.

    hourly    price, the inflow that is forecast, outflow and pond level by hour, one line per
              forecast (a run made with --hourly), each with its loss over the days shown.
              --days cuts a few days from a longer run, --forecast names the forecasts drawn, and
              --storm-scale draws the cases on a river with its storms scaled, over the inflow
              as observed
    years     loss against perfect foresight by water year, with the part on storm days (a table),
              and how much of the revenue lost is energy not generated
    rules     how often each real-time rule acted in each case of a run made with --hourly that
              shares the first case's other settings (a table)
    runs      the cases, solves and solve time of the runs of --name, a case that several of them
              hold counted in the first (a table)
    segments  loss against perfect foresight for every case of the run, over the whole period and
              split by water year, kind of day, season and, in a run with NWM, model version (a table)
    around    mean loss by day around a storm, for a few pond sizes (a table)
    storms    loss against perfect foresight by storm window, for every case of the run (a table)
    pond      loss against pond size, drawn from the run's table of segments. Left: the
              persistence loss a year on all days, on storm days and on ordinary days. Right: the
              loss on all days under each forecast of --forecast
    sweep     loss against pond size with a line for each value of --by, a setting the run also
              varies, drawn from the run's table of segments: a panel for each of --panels, all
              days or a period, and with --usd a panel of a period's loss in dollars before it.
              --split storm shows the storm windows as one period, in a file of its own
    peaks     the pond size at which the loss peaks against the forecast error: a point
              for the ordinary days and one for the storm days of each sweep of pond sizes in the
              runs of --name, from their tables of segments; with the table it is drawn from
    tornado   the persistence loss with one setting changed, as a multiple of the base case's at the
              same pond: a row for each change of the sensitivity analysis and a mark for the
              pond of each run of --name, the cases pooled from those runs; with its table
    window    what a planning window costs against pond size, a line per window: the persistence
              loss, with the band a scaled water value spans, and rolling perfect foresight's
              shortfall from one LP over the whole period
    bias      each forecast's flow for the committed day as a share of what arrived, for each river
              that is forecast

of a run with recreational releases:
    cost      what the releases cost a year, a missed one counted at its value: against how many
              are owed under perfect foresight, for a calendar and for days chosen over the
              season, and by forecast. With the table it is drawn from
    psi       the two rules for ψ against the number of releases owed: what each costs above the
              best possible, and what the forecast is worth under each
    terms     the cost of a release for each case that changes the first release case in one
              way, a row for each change

hourly and years use only the cases that share the first case's settings (other than the forecast).
"""

import argparse
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from hydro.forecasts import NWM_FORECASTS, day_ahead_share, nwm_versions, running_errors
from hydro.inputs import lone_storm_peaks, mean_inflow, storm_cutoff, storm_days, storm_windows, storms, water_year
from hydro.plant import load_plant
from hydro.releases import release_schedule
from hydro.results import (RELEASE, SETTINGS, daily_adjusted_revenue, loss_by_day, mean_around, paired_cases, read_cases, release_costs,
                           segment_losses, storm_losses)
from hydro.settings import BASE, MISSED_RELEASE_USD, RESULTS, SPRING_MONTHS
from hydro.simulate import WHOLE_PERIOD, inputs_for_run

BLUE, ORANGE, AQUA, PURPLE, RUST = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd0", "#a8421a"
NAVY, TEAL = "#041d40", "#00698e"
DARK, GRID, SHADE = "#52514e", "#8a8984", "#e6e5e1"
COLORS = {"perfect": BLUE, "persistence": ORANGE, "nwm": PURPLE, "nwm-shifted": AQUA}
INK, MUTED = "#333538", "#6b6e70"
LABELS = {"perfect": "Perfect foresight", "persistence": "Persistence", "nwm": "NWM uncorrected", "nwm-shifted": "NWM"}
ALL_DAYS = "all days"
# How a line reads in the legend for each setting a sweep can draw lines by.
BY_LABELS = {"storm_scale": "Storms × {:g}", "spring_storm_scale": "Spring storms × {:g}", "error_scale": "Forecast error × {:g}",
             "known_days": "Dam releases known {:g} days", "lead_h": "Schedule fixed {:g} h ahead"}
AS_OBSERVED = ("storm_scale", "spring_storm_scale")  # the settings whose value of 1 is the river as it was
# The periods a sweep can show, by the split of segment_losses they come from: each one's label and colour.
SWEEP_PERIODS = {
    "period": {"other days": ("ordinary days", GRID), "storms Jun-Feb": ("June–February storm days", RUST),
               "storms Mar-May": ("March–May storm days", BLUE)},
    "storm": {"other days": ("ordinary days", GRID), "storm windows": ("storm days", RUST)},
}
# Around a storm: the pond sizes shown (days of mean inflow; None is the plant's own), and the days
# before and after the day of peak flow.
AROUND_PONDS = (0.1, None, 5.0)
AROUND_DAYS = (3, 6)
# The sensitivity figure, top to bottom: under each theme, a row for one setting changed from the base case. A row is
# (setting, the values it takes, how the row reads, how the base case's value reads). Where it takes several values,
# each pond shows the one that moves its loss most. Components forecast read as their share of mean inflow, and a
# forecast's row is its loss over persistence's.
SENSITIVITY = {
    "THE RIVER": [("forecast_components", ["regulated+passumpsic+natural"], "Inflow forecast: {:.0%}", "{:.0%}"),
                  ("known_days", [1], "Dam flows known: {} day", "{} days"),
                  ("forecast_components", ["natural"], "Inflow forecast: {:.0%}", "{:.0%}")],
    "THE FORECAST": [("forecast", ["nwm"], "{}", "{}"), ("forecast_days", [3], "Forecast covers: {} days", "{} days"),
                     ("forecast_days", [10], "Forecast covers: {} days", "{} days"), ("forecast", ["nwm-shifted"], "{}", "{}")],
    "THE MARKET": [("settlement", ["day-ahead"], "Settlement: {}", "{}"), ("lead_h", [0], "Commit: at midnight", "{} h ahead")],
    "THE PLAN": [("window_days", [7], "Planning window: {} days", "{} days"), ("price_days", [7], "Prices known: {} days", "{} days"),
                 ("mu_scale", [0.5, 1.5], "Water value μ: ± 50%", "η × mean price")],
}
SAME_CFS = 1e-6       # flows this close are the same: the solver's noise
SAME_MULTIPLE = 0.04  # two ponds' multiples of the base loss this close are drawn as one mark inside the other
# The rows of the terms figure, top to bottom, under their themes: each setting's title and how a value of it reads.
RELEASE_TERMS = {"THE RELEASE": {"release_start_h": ("Start", "{:02.0f}:00"), "release_cfs": ("Flow", "{:,.0f} cfs"),
                                 "release_length_h": ("Length", "{:.0f} h")},
                 "THE DAYS": {"release_on": ("Day", "{}"), "release_pick": ("Days chosen", "{}")}}
BIAS_DAYS = 31  # days in the running median of a forecast's share of the flow that arrived
BIAS_RANGE = (0, 2)  # the shares that figure shows
RIVERS = {"passumpsic": "Passumpsic River", "natural": "Local inflow (White River gauge)"}  # how a forecast component reads
PAGE_WIDTH = (6.5, 5.0)  # inches: full text width of the report; vertical space is the constraint
EXACT_TO_DAYS = 10  # a larger pond's loss is directional, the water left at the end of a plan being a large part of it: drawn dashed
POND_TICKS = (0, 0.02, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 100)  # the pond sizes labelled; 0.05 and 50 have no room for one
NEAR_PEAK = 0.95   # a pond counts as at the peak of the loss when its loss is at least this share of the highest
INTERVAL_PCT = 95  # of the losses found when a run's water years are drawn again, the share a band around its loss holds
RESAMPLES = 4000   # how many times they are drawn
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8.5,
                     "axes.titlesize": 8.5, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": DARK, "axes.linewidth": 0.7, "axes.labelcolor": INK, "text.color": INK, "xtick.color": DARK,
                     "ytick.color": DARK, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.minor.width": 0.5})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="plant config, such as config/wilder.yaml")
    ap.add_argument("figure", choices=FIGURES)
    ap.add_argument("--name", nargs="+", default=["scratch"], help="the run to draw from; a tornado, peaks or runs takes several")
    ap.add_argument("--split", choices=SWEEP_PERIODS, default="period",
                    help="the periods a sweep shows: storm windows by season beside the other days, or (storm) as one")
    ap.add_argument("--by", choices=SETTINGS, help="the setting a sweep's run also varies: a line for each of its values")
    ap.add_argument("--panels", nargs="+", default=[ALL_DAYS], choices=[ALL_DAYS, *dict.fromkeys(p for s in SWEEP_PERIODS.values() for p in s)],
                    help="with --by, the days each panel shows: all of them, or a period of the split")
    ap.add_argument("--usd", action="store_true", help="a sweep's loss in a period in $ thousand a year too, in a panel before its share of revenue")
    ap.add_argument("--days", nargs=2, metavar=("FIRST", "LAST"),
                    help="the days an hourly figure shows, cut from a longer run, in a file named for the first; all of the run if left out")
    ap.add_argument("--forecast", nargs="+", choices=LABELS,
                    help="the forecasts an hourly, pond, peaks, cost, psi, terms or rules figure shows; all of the run's if left out")
    ap.add_argument("--storm-scale", type=float,
                    help="an hourly figure of the run's cases at this storm scale, with the inflow as observed under theirs")
    args = ap.parse_args()

    draw, rows_per, ending = FIGURES[args.figure]
    name = args.name[0]
    cases = read_cases(RESULTS / f"{name}.csv")
    time_col = {"hourly": "t", "daily": "day"}.get(rows_per)
    rows = pd.read_csv(RESULTS / f"{name}_{rows_per}.csv.gz", index_col=["case", time_col], parse_dates=[time_col]) if time_col else None

    inflow_cfs = mean_inflow(load_plant(args.config))
    own = load_plant(args.config, mean_inflow_cfs=inflow_cfs)
    # Each case's pond on the observed river, whatever river it was run on: storm windows are judged on that one.
    plants = {case: load_plant(args.config, days, inflow_cfs) for case, days in cases["storage_days"].items()}
    inputs = inputs_for_run(own, cases["start"].min(), cases["end"].max(), cases["window_days"].max(), cases["lead_h"].max())
    path = RESULTS / f"{name}_{args.figure}{ending}"

    if args.figure in ("cost", "psi", "terms") and args.forecast:
        cases = cases[cases["forecast"].isin(args.forecast)]
    if args.figure in ("segments", "storms", "cost", "psi"):
        draw(cases, plants, inputs, rows, path)
    elif args.figure == "tornado":
        draw([read_cases(RESULTS / f"{n}.csv") for n in args.name], inputs, path, own)
    elif args.figure == "window":
        draw(cases, path, own["model"]["storage_days"])
    elif args.figure == "terms":
        draw(cases, path)
    elif args.figure == "runs":
        draw({n: read_cases(RESULTS / f"{n}.csv") for n in args.name}, path)
    elif args.figure == "rules":
        draw(cases[cases["forecast"].isin(args.forecast)] if args.forecast else cases, rows, own, path)
    elif args.figure == "bias":
        draw(own, inputs, cases, path)
    elif args.figure == "around":
        draw(cases, plants, inputs, rows, path, own["model"]["storage_days"])
    elif args.figure == "peaks":
        draw([pd.read_csv(RESULTS / f"{n}_segments.csv") for n in args.name], args.config, path, args.forecast)
    elif args.figure == "pond":
        draw(cases, pd.read_csv(RESULTS / f"{name}_segments.csv"), path, own, args.forecast)
    elif args.figure == "sweep":
        if not args.by:
            ap.error("a sweep needs --by")
        if args.split != ap.get_default("split"):
            path = path.with_stem(f"{path.stem}_{args.split}")
        path = path.with_stem(f"{path.stem}_{args.by}")
        draw(cases, pd.read_csv(RESULTS / f"{name}_segments.csv"), path, own, args.split, args.by, args.panels, args.usd)
    elif args.figure == "hourly":
        others = [c for c in SETTINGS if c not in ("forecast", "storm_scale")]
        first = cases.iloc[0]
        hours = slice(None) if args.days is None else slice(pd.Timestamp(args.days[0]), pd.Timestamp(args.days[1]) + pd.Timedelta(hours=23))

        def cases_at(storm_scale):  # the run's cases on the river with its storms at this scale, in the legend's order
            at = (cases[others] == first[others]).all(axis=1) & (cases["storm_scale"] == storm_scale)
            return {f: case for f in args.forecast or LABELS for case in cases.index[at & (cases["forecast"] == f)]}

        scale = first["storm_scale"] if args.storm_scale is None else args.storm_scale
        shown = cases_at(scale)
        if "perfect" not in shown:
            raise SystemExit("the run has no perfect-foresight case to compare against")
        runs = {f: rows.loc[case].loc[hours] for f, case in shown.items()}
        observed = rows.loc[cases_at(1.0)["perfect"]].loc[hours] if scale != 1 else None
        plant = plants[cases.index[0]]
        daily = pd.read_csv(RESULTS / f"{name}_daily.csv.gz", index_col=["case", "day"], parse_dates=["day"])
        days = slice(runs["perfect"].index[0].normalize(), runs["perfect"].index[-1].normalize())
        lost = {f: loss_by_day(plant, inputs, daily.loc[shown["perfect"]], daily.loc[case]).loc[days, ["loss_usd", "perfect_usd"]].sum()
                for f, case in shown.items() if f != "perfect"}
        if args.days:
            path = path.with_stem(f"{path.stem}_{args.days[0]}")
        if observed is not None:
            path = path.with_stem(f"{path.stem}_storms_x{scale:g}")
        draw(plant, inputs, runs, lost, path, observed)
    else:
        others = [c for c in SETTINGS if c != "forecast"]
        shown = cases.index[(cases[others] == cases[others].iloc[0]).all(axis=1) & (cases["forecast"] != WHOLE_PERIOD)]
        runs = {cases.at[case, "forecast"]: rows.loc[case] for case in shown}
        if "perfect" not in runs:
            raise SystemExit("the run has no perfect-foresight case to compare against")
        draw(plants[shown[0]], inputs, runs, path)
    print(f"\twrote {path.relative_to(RESULTS.parent)}")


def plot_hourly(plant, inputs, runs, lost, path, observed=None):
    """Price, the inflow that is forecast, outflow and pond level by hour, a line for each forecast.

    Blue is perfect foresight throughout: in the inflow panel it is the actual inflow, and the
    dashed lines are the forecasts each method made when that day's schedule was fixed. The inflow
    panel shows only the part that is forecast: known components such as upstream releases are the
    same in every case, so leaving them out isolates the forecast error. Perfect foresight's outflow
    is shaded under the others'. A dot on a pond level is an hour the schedule could not be kept.

    `lost` gives each forecast's loss_usd over the hours shown and the perfect_usd it is a share of,
    for the legend. Where the runs are on a river with its storms scaled, `observed` is perfect
    foresight on the observed river, and its inflow is drawn in grey under theirs.
    """
    perfect = runs["perfect"]
    t = perfect.index
    known = inputs.loc[t, [c["name"] for c in plant["inflow"]["components"] if not c["forecast"]]].sum(axis=1)
    fig, ax = plt.subplots(4, 1, figsize=(PAGE_WIDTH[0], 3.4), sharex=True, layout="constrained", height_ratios=[1, 2, 2, 2])
    price, inflow, outflow, level = ax
    for a in ax:
        for h in t[perfect["release_flow"] > 0]:
            a.axvspan(h, h + pd.Timedelta(hours=1), color=SHADE, lw=0)

    price.plot(t, perfect["lmp_da"], color=DARK, lw=0.9, drawstyle="steps-post")
    price.set_ylabel("Price\n($/MWh)")  # the labels are set level, beside their panels, below

    if observed is not None:
        inflow.plot(t, (observed["inflow"] - known) / 1e3, color=GRID, lw=1.1)
    inflow.plot(t, (perfect["inflow"] - known) / 1e3, color=BLUE, lw=1.6)
    for f, h in runs.items():
        if f != "perfect":
            inflow.plot(t, (h["inflow_fc"] - known) / 1e3, color=COLORS[f], lw=1.3, ls=(0, (4, 2)), drawstyle="steps-post")
    inflow.set_ylabel("Undammed\ninflow\n(thousand cfs)")

    outflow.fill_between(t, (perfect["q"] + perfect["s"]) / 1e3, step="post", color=BLUE, alpha=0.25, lw=0)
    for f, h in reversed(runs.items()):
        if f != "perfect":
            outflow.plot(t, (h["q"] + h["s"]) / 1e3, color=COLORS[f], lw=1.1, drawstyle="steps-post")
        level.plot(t, h["elev_ft"], color=COLORS[f], lw=1.6)
        level.scatter(t[h["forced"]], h["elev_ft"][h["forced"]], color=COLORS[f], s=7, zorder=3)
    outflow.set_ylim(0)
    capacity = plant["model"]["q_max"]
    if max((h["q"] + h["s"]).max() for h in runs.values()) > capacity:  # what is above the turbines' capacity is spilled
        outflow.axhline(capacity / 1e3, color=GRID, lw=0.8, ls=":")
        outflow.annotate("turbine capacity", (t[0], capacity / 1e3), xytext=(3, 3), textcoords="offset points", color=MUTED, fontsize=8)
        for f, h in runs.items():
            if f != "perfect":
                outflow.fill_between(t, capacity / 1e3, (h["q"] + h["s"]) / 1e3, where=h["q"] + h["s"] > capacity, step="post", color=COLORS[f],
                                     alpha=0.3, lw=0)
        most = max(runs.values(), key=lambda h: h["s"].sum())
        outflow.annotate("spilled", (most["s"].idxmax(), (most["q"] + most["s"]).max() / 1e3), xytext=(8, -2), textcoords="offset points",
                         color=MUTED, fontsize=8)
    outflow.set_ylabel("Outflow\n(thousand cfs)")
    for level_ft in plant["reservoir"]["band_ft"]:
        level.axhline(level_ft, color=GRID, lw=0.8, ls=":")
    level.set_ylabel("Pond level\n(ft)")

    level.xaxis.set_major_locator(mdates.DayLocator())
    level.xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
    level.set_xlim(t[0], t[-1] + pd.Timedelta(hours=1))
    for a in ax:
        a.grid(axis="x", color=SHADE, lw=0.5)
        a.set_axisbelow(True)
        a.yaxis.label.set(rotation=0, ha="right", va="center")
        a.yaxis.set_label_coords(-0.075, 0.5)

    usd = lambda x: f"${x / 1e3:.1f}k" if abs(x) < 1e5 else f"${x / 1e3:.0f}k"
    reads = {f: f"{LABELS[f]}: {usd(lost[f]['loss_usd'])} less ({100 * lost[f]['loss_usd'] / lost[f]['perfect_usd']:.1f}%)" for f in lost}
    of_all = next(iter(lost.values()))["perfect_usd"] if lost else None
    reads["perfect"] = "The river, and perfect foresight" + (f": {usd(of_all)}" if lost else "")
    key = [(Line2D([], [], color=COLORS[f], lw=1.6), reads[f]) for f in runs]
    if observed is not None:
        key.append((Line2D([], [], color=GRID, lw=1.1), "Inflow as observed"))
    if (perfect["release_flow"] > 0).any():
        key.append((Patch(color=SHADE), "Recreational release"))
    fig.legend(*zip(*key), loc="outside upper left", ncol=len(key), frameon=False, handlelength=1.4, handletextpad=0.5, columnspacing=1.2,
               borderaxespad=0)
    fig.savefig(path, dpi=600)
    plt.close(fig)


def table_years(plant, inputs, runs, path):
    """One row per forecast and water year, and their sum."""
    storm = storm_days(plant, inputs)
    rows = []
    for f, daily in runs.items():
        if f == "perfect":
            continue
        by_day = loss_by_day(plant, inputs, runs["perfect"], daily)
        on_storm_days = storm.reindex(by_day.index)
        for year, days in by_day.groupby(water_year(by_day.index)):
            rows.append({
                "water_year": str(year), "forecast": f,
                **days.sum(), "forced_h": int(days["forced_h"].sum()),
                "days": len(days), "storm_days": int(on_storm_days[days.index].sum()),
                "storm_loss_usd": days.loc[on_storm_days[days.index], "loss_usd"].sum(),
            })
    years = pd.DataFrame(rows)
    total = years.groupby("forecast", as_index=False).sum(numeric_only=True).assign(water_year="all")
    table = pd.concat([years, total], ignore_index=True)
    table.insert(4, "loss_pct", 100 * table["loss_usd"] / table["perfect_usd"])
    table["storm_loss_pct"] = 100 * table["storm_loss_usd"] / table["loss_usd"]
    table.to_csv(path, index=False)
    print(table.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    sold = {f: (plant["model"]["eta"] * daily["q"].sum(), daily["revenue"].sum()) for f, daily in runs.items()}  # MWh, $
    for f, t in table[table["water_year"] != "all"].groupby("forecast"):
        not_generated = (sold["perfect"][0] - sold[f][0]) * sold["perfect"][1] / sold["perfect"][0]  # at perfect foresight's mean price
        print(f"\t{f}: mean loss {t['loss_usd'].mean():,.0f} $ a year; "
              f"{t['loss_pct'].min():.2f}% to {t['loss_pct'].max():.2f}% by water year; "
              f"{not_generated / (sold['perfect'][1] - sold[f][1]):.0%} of the revenue lost is energy not generated, the rest a lower price")


def table_runs(runs, path):
    """The size of a study: for each of `runs`, by name, its cases, those no earlier run holds,
    and the solves and solve time (hours, summed over cases) of those."""
    seen, rows = set(), []
    for name, cases in runs.items():
        settings = cases[SETTINGS].astype(str).agg("|".join, axis=1)
        new = ~settings.isin(seen)
        seen |= set(settings)
        rows.append({"run": name, "cases": len(cases), "new_cases": int(new.sum()), "solves": int(cases.loc[new, "solves"].sum()),
                     "solve_h": cases.loc[new, "wall_s"].sum() / 3600})
    table = pd.DataFrame(rows)
    table.loc[len(table)] = ["all", *table.drop(columns="run").sum()]
    table.to_csv(path, index=False)
    print(table.to_string(index=False, float_format=lambda x: f"{x:,.1f}"))


def table_rules(cases, hourly, plant, path):
    """How often each real-time rule acted in the cases that share the first one's settings other
    than the forecast: one row per forecast, with the days its ramp link to the day before was
    waived, the hours its turbines left the schedule, the hours they moved by more than the ramp
    limit, and the hours a planned spill was not carried out in full."""
    others = [c for c in SETTINGS if c != "forecast"]
    shown = cases[(cases[others] == cases[others].iloc[0]).all(axis=1) & (cases["forecast"] != WHOLE_PERIOD)]
    rows = []
    for case, settings in shown.iterrows():
        hours = hourly.loc[case]
        rows.append({"forecast": settings["forecast"], "days": settings["solves"], "hours": len(hours),
                     "ramp_waived_days": settings["ramp_waived_days"], "off_schedule_h": int(hours["forced"].sum()),
                     "over_ramp_h": int((hours["q"].diff().abs() > plant["model"]["f_ramp"] + SAME_CFS).sum()),
                     "spill_held_h": int((hours["s"] < hours["s_plan"] - SAME_CFS).sum())})
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    print(table.to_string(index=False))


def table_segments(cases, plants, inputs, daily, path):
    """The table of segment_losses. Printed over the whole period, with the settings the run varies."""
    table = segment_losses(cases, plants, inputs, daily)
    table.to_csv(path, index=False)
    varied = [c for c in SETTINGS if table[c].nunique() > 1]
    whole = table.loc[table["split"] == "all", [*varied, "perfect_usd", "loss_usd", "loss_pct", "extra_spill_af", "forced_h"]]
    print(whole.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


def table_storms(cases, plants, inputs, daily, path):
    """The table of storm_losses. Printed for its first case: the storms behind the windows, the
    loss by how much of a window is above turbine capacity and by season, and the costliest windows."""
    table = storm_losses(cases, plants, inputs, daily)
    table.to_csv(path, index=False)
    first = table[(table[SETTINGS] == table.iloc[0][SETTINGS]).all(axis=1)]
    plant = plants[cases.index[0]]
    found = storms(plant, inputs)["steepest"].between(cases["start"].min(), pd.Timestamp(cases["end"].max()) + pd.Timedelta(hours=23))
    print(f"\tstorms: a rise of natural inflow above {storm_cutoff(plant):,.0f} cfs; {found.sum()} in the run's period, "
          f"in {len(first)} windows of {first['days'].sum()} days")
    sizes = pd.cut(first["above_capacity"], [-1, 0, 0.25, 0.75, 1], labels=["never", "up to 1/4", "1/4 to 3/4", "more"])
    for title, groups in (("share of hours above turbine capacity", sizes), ("season", first["season"])):
        by = first.groupby(groups, observed=True)
        print(pd.DataFrame({"windows": by.size(), "days": by["days"].sum(), "loss_usd": by["loss_usd"].sum(),
                            "usd_per_window": by["loss_usd"].mean(), "loss_pct": 100 * by["loss_usd"].sum() / by["perfect_usd"].sum(),
                            "loss_share_pct": by["loss_share_pct"].sum()}).rename_axis(title)
              .to_string(float_format=lambda x: f"{x:,.1f}"))
    shown = ["first_day", "days", "storms", "rise_cfs", "season", "peak_cfs", "above_capacity", "loss_usd", "loss_pct", "loss_share_pct"]
    print(first.nlargest(10, "loss_usd")[shown].to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


def table_around(cases, plants, inputs, daily, path, own_days):
    """Mean persistence loss on each day counted from a storm's day of peak flow, for the ponds of
    AROUND_PONDS among the cases that share the first one's other settings. The storms are those
    alone in their window. own_days is the plant's own pond."""
    peaks = lone_storm_peaks(plants[cases.index[0]], inputs)
    fixed = [c for c in SETTINGS if c != "storage_days"]
    first = next(paired_cases(cases))[1]
    ponds = {}
    for case, settings, perfect in paired_cases(cases):
        shown = any(abs(settings["storage_days"] - (pond or own_days)) < 1e-6 for pond in AROUND_PONDS)
        if shown and (settings[fixed] == first[fixed]).all():
            by_day = loss_by_day(plants[case], inputs, daily.loc[perfect], daily.loc[case])
            ponds[settings["storage_days"]], count = mean_around(by_day, peaks, *AROUND_DAYS)
    table = pd.concat(ponds, names=["storage_days"]).sort_index()
    table.to_csv(path)
    print(f"\tloss_usd a day, the mean of {count} storms alone in their window, by day from the day of peak flow")
    print(table["loss_usd"].unstack("day").to_string(float_format=lambda x: f"{x:,.0f}"))


def plot_pond(cases, segments, path, plant, forecasts):
    """Loss against pond size, for the cases that share the first one's other settings.
    Left: the persistence loss a year on all days, on storm days and on ordinary days, each the
    sum of its days in `segments` (the table of segment_losses), so the two kinds add up to all days.
    Right: the loss on all days under each of `forecasts` (all but perfect foresight if None), as
    a share of perfect-foresight revenue, the period scored as one, in the band of resampled_loss.
    A line is dashed beyond EXACT_TO_DAYS, with its highest point up to there marked. The dotted
    line is the plant's own pond.
    """
    fixed = [c for c in SETTINGS if c not in ("storage_days", "forecast")]
    alike = lambda table: table[(table[fixed] == cases.iloc[0][fixed]).all(axis=1)]
    by_segment = alike(segments)
    days = by_segment[(by_segment["forecast"] == "persistence") & by_segment["split"].isin(["all", "storm"])]
    usd_k = days.pivot(index="storage_days", columns="segment", values="loss_usd") / (cases["solves"].iloc[0] / 365.25) / 1e3
    pct = alike(cases).pivot(index="storage_days", columns="forecast", values="loss_pct").drop(columns="perfect")
    own_days = plant["model"]["storage_days"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(PAGE_WIDTH[0], 2.75), layout="constrained")
    for segment, label, color in (("all", "All days", ORANGE), ("storm windows", "Storm days", RUST), ("other days", "Ordinary days", GRID)):
        pond_line(left, usd_k[segment], color, label, "{x:g} days", beside=segment == "all")
    left.set_title("Persistence loss by kind of day\n($ thousand a year)")
    for forecast in [f for f in LABELS if f in (forecasts or pct.columns) and f in pct.columns]:
        low, high = resampled_loss(by_segment[(by_segment["forecast"] == forecast) & (by_segment["split"] == "water_year")])
        right.fill_between(pct.index, low, high, color=COLORS[forecast], alpha=0.16, lw=0)
        pond_line(right, pct[forecast], COLORS[forecast], LABELS[forecast], "{y:.2f}%", beside=True)
    right.fill_between([], [], [], color=DARK, alpha=0.16, lw=0, label=f"{INTERVAL_PCT}% CI")
    right.set_title("Loss on all days by forecast\n(% of perfect-foresight revenue)")
    pond_axes((left, right), pct.index.max(), own_days)
    pond_legends((left, right), plant, "upper right")
    fig.savefig(path, dpi=600)
    plt.close(fig)


def resampled_loss(years):
    """How far a loss over the whole run depends on the water years the run happens to hold: the
    loss, as a share of perfect-foresight revenue, of RESAMPLES runs made of as many water years
    drawn from its own with replacement. `years` is one forecast's rows of segment_losses by
    water year.

    Outputs: (lower, upper) ends of the middle INTERVAL_PCT% of those losses, at each pond size
    """
    loss, perfect = (years.pivot(index="storage_days", columns="segment", values=column).to_numpy() for column in ("loss_usd", "perfect_usd"))
    drawn = np.random.default_rng(0).integers(0, loss.shape[1], (RESAMPLES, loss.shape[1]))
    losses = 100 * loss[:, drawn].sum(axis=2) / perfect[:, drawn].sum(axis=2)
    return np.percentile(losses, [(100 - INTERVAL_PCT) / 2, (100 + INTERVAL_PCT) / 2], axis=1)


def pond_line(ax, values, color, label, peak=None, beside=False):
    """A line against pond size, dashed beyond EXACT_TO_DAYS. Its highest point up to there is
    marked, and labelled with `peak` if given, a format of the point's x and y: above the point,
    or `beside` it, up and to its left, where a label above would run into the plant's own pond."""
    exact = values.loc[:EXACT_TO_DAYS]
    ax.plot(exact, color=color, lw=1.8, solid_capstyle="round", label=label)
    ax.plot(values.loc[EXACT_TO_DAYS:], color=color, lw=1.3, ls=(0, (3, 2)))
    x, y = exact.idxmax(), exact.max()
    ax.plot(x, y, "o", ms=5.5, color=color, mec="white", mew=1.1, zorder=4)
    if peak:
        ax.annotate(peak.format(x=x, y=y), (x, y), xytext=(-5 if beside else 0, 7), textcoords="offset points",
                    ha="right" if beside else "center", va="center", fontsize=8)


def pond_legends(ax, plant, loc):
    """Finish each of ax, a panel of pond_lines after pond_axes: room above the lines for their
    labels, the plant's name beside the line at its own pond, and the legend at `loc`, if any."""
    for a in ax:
        a.set_ylim(0, 1.2 * a.dataLim.y1)
        a.text(1.12 * plant["model"]["storage_days"], 0.985, plant["name"].capitalize(), transform=a.get_xaxis_transform(), ha="left",
               va="top", color=MUTED)
        if loc:
            a.legend(loc=loc, frameon=True, facecolor="white", edgecolor="none", framealpha=1, handlelength=1.3, borderaxespad=0.1,
                     borderpad=0.2, labelspacing=0.25)


def pond_axes(ax, largest_days, own_days):
    """Each of ax as a sweep's panel: pond size across, from none to just past largest_days. The
    axis is even up to 0.02 days, which makes room for a plant with no pond, and from there in
    even steps per factor of ten, with a gridline at 1, 2 and 5 of each; a dotted line at the
    plant's own pond, of own_days days."""
    ticks = [t for t in POND_TICKS if t <= largest_days]
    for a in ax:
        a.set_xscale("symlog", linthresh=0.02, linscale=0.35)
        a.set_xticks(ticks, [f"{t:g}" for t in ticks])
        a.set_xticks([t for t in (0.05, 50) if t <= largest_days], minor=True)
        a.tick_params(axis="x", which="minor", length=2)
        a.set_xlim(0, 1.15 * largest_days)
        a.set_xlabel("Pond size (days of mean inflow)")
        a.axvline(own_days, color=DARK, lw=0.8, ls=":")
        a.axhline(0, color=DARK, lw=0.6)
        a.grid(which="both", color=SHADE, lw=0.5)
        a.set_axisbelow(True)


def plot_sweep(cases, segments, path, plant, split, by, shown, usd):
    """Persistence loss against pond size with a line for each value of the setting `by`, among the
    cases of `segments` (the table of segment_losses) that share the first one's other settings.
    A panel for each of `shown`: ALL_DAYS, as a share of perfect-foresight revenue; or a period of
    SWEEP_PERIODS[split], as a share of the perfect-foresight revenue of its own days, with a
    panel before it in $ thousand a year if `usd`. The lines are pond_line's: the base-case
    value's in the period's colour, a smaller value's lighter and a larger one's darker. By
    forecast, each forecast's loss is a line in that forecast's own colour.
    """
    fixed = [c for c in SETTINGS if c not in ("storage_days", by)]
    rows = segments[(segments[fixed] == segments.iloc[0][fixed]).all(axis=1)]
    by_forecast = by == "forecast"
    values = [f for f in LABELS if f in set(rows[by])] if by_forecast else sorted(rows[by].unique())
    steps = [0 if by_forecast else sum(v > BASE[by] for v in values[:i + 1]) - sum(v < BASE[by] for v in values[i:])
             for i in range(len(values))]

    def shade(color, step):  # towards white below the base case's value, towards black above it
        rgb, end = mcolors.to_rgb(color), (0.0 if step > 0 else 1.0)
        mix = 0.75 * abs(step) / max(max(steps), -min(steps), 1)
        return tuple(c + mix * (end - c) for c in rgb)

    def name(value):
        return LABELS[value] if by_forecast else "As observed" if by in AS_OBSERVED and value == 1 else BY_LABELS.get(by, by + " {:g}").format(value)

    panels = [(days, in_usd) for days in shown for in_usd in ((True, False) if usd and days != ALL_DAYS else (False,))]
    fig, ax = plt.subplots(1, len(panels), figsize=(PAGE_WIDTH[0] * min(len(panels), 2) / 2, 2.75), layout="constrained", squeeze=False)
    for a, (days, in_usd) in zip(ax[0], panels):
        label, color = ("all days", ORANGE) if days == ALL_DAYS else SWEEP_PERIODS[split][days]
        part = rows[rows["split"] == "all"] if days == ALL_DAYS else rows[(rows["split"] == split) & (rows["segment"] == days)]
        lines = part.pivot(index="storage_days", columns=by, values="loss_usd" if in_usd else "loss_pct")
        if in_usd:
            lines /= 1e3 * cases["solves"].iloc[0] / 365.25
        for value, step in reversed(list(zip(values, steps))):  # the legend from the largest value down, as the lines mostly lie
            pond_line(a, lines[value].dropna(), COLORS[value] if by_forecast else shade(color, step), name(value))
        unit = "$ thousand a year" if in_usd else "% of perfect-foresight revenue" + ("" if days == ALL_DAYS else " on those days")
        a.set_title(f"{'Loss' if by_forecast else 'Persistence loss'} on {label}\n({unit})")
    pond_axes(ax[0], rows["storage_days"].max(), plant["model"]["storage_days"])
    inside = len(values) <= 3  # more lines than that and a legend does not fit in a panel: one under them all, in the first panel's shades
    pond_legends(ax[0], plant, "best" if inside else None)
    if not inside:
        fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=len(values), frameon=False, handlelength=1.3,
                   columnspacing=1.2)
    fig.savefig(path, dpi=600)
    plt.close(fig)


def forecast_errors(config, case):
    """A case's mean forecast error (days of mean inflow), as running_errors measures it. Storm
    windows are those of the river as observed.

    Outputs: (the mean on ordinary days, the mean over the storm windows of the largest error in
             each, the same over the windows outside spring)
    """
    inflow_cfs = mean_inflow(load_plant(config))
    span = case["start"], case["end"], case["window_days"], case["lead_h"]
    observed = load_plant(config, mean_inflow_cfs=inflow_cfs)
    windows, window = storm_windows(observed, inputs_for_run(observed, *span))
    plant = load_plant(config, mean_inflow_cfs=inflow_cfs, storm_scale=case["storm_scale"], spring_storm_scale=case["spring_storm_scale"])
    days = pd.date_range(case["start"], case["end"], freq="D")
    error = running_errors(plant, inputs_for_run(plant, *span), days, case["forecast"], case["lead_h"],
                           case["forecast_components"].split("+"), case["error_scale"]) / (24 * inflow_cfs)
    in_window = window.reindex(days)
    largest = error[in_window > 0].groupby(in_window).max()
    outside_spring = ~windows.loc[largest.index, "peak_day"].dt.month.isin(SPRING_MONTHS)
    return error[in_window == 0].mean(), largest.mean(), largest[outside_spring].mean()


def plot_peaks(runs, config, path, forecasts):
    """The pond size at which the loss peaks against the forecast error. The table goes beside the
    figure.

    There is a point for the ordinary days and one for the storm days of each sweep of pond sizes
    in `runs`, each a run's table of segment_losses. A sweep is the cases of a run that share its
    first case's settings other than pond size, the forecast (one of `forecasts`, any if None) and
    the scales of its error and of the storms; one an earlier run holds is left out. A plant's
    config is beside `config`.

    The peak is the pond with the highest loss, on a bar over the ponds whose loss is at least
    NEAR_PEAK of it. The error is forecast_errors' for those days; with storms scaled, the storm
    days are those outside spring, whose storms are the ones scaled. A sweep with its error or its
    storms scaled is drawn hollow.
    """
    varied = ["forecast", "error_scale", "storm_scale"]
    fixed = [c for c in SETTINGS if c not in ("storage_days", *varied)]
    points = {}
    for segments in runs:
        alike = segments[(segments[fixed] == segments.iloc[0][fixed]).all(axis=1) & segments["forecast"].isin(forecasts or LABELS)]
        for values, sweep in alike.groupby(varied):
            case = sweep.iloc[0]
            if (case["plant"], *values, "ordinary days") in points:
                continue
            ordinary, storm, scaled_storm = forecast_errors(Path(config).with_name(f"{case['plant']}.yaml"), case)
            storm_days_of = ("period", "storms Jun-Feb", scaled_storm) if case["storm_scale"] != 1 else ("storm", "storm windows", storm)
            for kind, (split, segment, error) in (("ordinary days", ("storm", "other days", ordinary)), ("storm days", storm_days_of)):
                on_days = sweep[(sweep["split"] == split) & (sweep["segment"] == segment)]
                loss = on_days.set_index("storage_days")["loss_usd"].sort_index()
                at_peak = loss.index[loss >= NEAR_PEAK * loss.max()]
                points[(case["plant"], *values, kind)] = {"error_days": error, "peak_days": loss.idxmax(), "low_days": at_peak.min(),
                                                          "high_days": at_peak.max()}
    table = pd.DataFrame(points).T.rename_axis(["plant", *varied, "days"]).astype(float)
    table["peak_over_error"] = table["peak_days"] / table["error_days"]
    table.to_csv(path.with_suffix(".csv"))
    print(table.to_string(float_format=lambda x: f"{x:.3g}"))
    within = table["peak_over_error"].between(1, 4)
    print(f"\t{within.sum()} of {len(table)} peaks within a factor of two of twice the error; median {table['peak_over_error'].median():.2f} times it")

    fig, ax = plt.subplots(figsize=(PAGE_WIDTH[0], 3.0), layout="constrained")
    errors = np.array([table["error_days"].min() / 2, table["error_days"].max() * 2])
    scaled = (table.index.get_level_values("error_scale") != 1) | (table.index.get_level_values("storm_scale") != 1)
    for kind, color in (("ordinary days", GRID), ("storm days", RUST)):
        of_kind = table.index.get_level_values("days") == kind
        ax.vlines(table.loc[of_kind, "error_days"], table.loc[of_kind, "low_days"], table.loc[of_kind, "high_days"], color=color, lw=1, alpha=0.6)
        ax.plot(table.loc[of_kind & ~scaled, "error_days"], table.loc[of_kind & ~scaled, "peak_days"], "o", ms=5.5, color=color, mec="white",
                mew=1, zorder=3, label=kind.capitalize())
        ax.plot(table.loc[of_kind & scaled, "error_days"], table.loc[of_kind & scaled, "peak_days"], "o", ms=4.5, color="white", mec=color,
                mew=1.4, zorder=3)
    ax.plot([], [], "o", ms=4.5, color="white", mec=DARK, mew=1.4, label="Error or storms scaled")
    ax.plot(errors, 2 * errors, color=DARK, lw=0.8, ls=":", label="2 × the error")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*errors)
    ax.set_ylim(table["low_days"].min() / 2, table["high_days"].max() * 2)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(lambda value, _: f"{value:g}")
    ax.grid(color=SHADE, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Forecast error (days of mean inflow)")
    ax.set_ylabel("Pond size at which the loss peaks\n(days of mean inflow)")
    ax.legend(loc="upper left", frameon=False, borderaxespad=0.2, labelspacing=0.25)
    fig.savefig(path, dpi=600)
    plt.close(fig)


def plot_window(cases, path, own_days):
    """What a planning window costs, against pond size, with a line for each window of the run; a
    window run at only some ponds is a check on the others, dashed.
    Left: the persistence loss, with a band where the run also scales the water value: the loss is
    somewhere in the band, whichever scale is right.
    Right: what rolling perfect foresight falls short of one LP over the whole period, the most
    any plan can earn, as a share of that.
    A window is long enough for a pond where its loss sits on a longer window's with no band to
    speak of, and its plan is close to the best.
    """
    loss = cases[cases["forecast"] == "persistence"].pivot(index="storage_days", columns=["window_days", "mu_scale"], values="loss_pct")
    adj = cases[cases["mu_scale"] == BASE["mu_scale"]].pivot(index="storage_days", columns=["forecast", "window_days"], values="adj_revenue")
    shortfall = 100 * (1 - adj["perfect"].div(adj[WHOLE_PERIOD].max(axis=1), axis=0))  # the LP is the same on every window
    windows = sorted(shortfall.columns)
    scales = sorted(loss.columns.get_level_values("mu_scale").unique())

    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(1, 2, figsize=(PAGE_WIDTH[0], 3.8), layout="constrained")
        for window, color in zip(windows, [ORANGE, BLUE, DARK, AQUA]):
            line = loss[(window, BASE["mu_scale"])].dropna()
            look = dict(lw=1.8) if len(line) == len(loss) else dict(lw=1, ls="--")
            ax[0].plot(line, color=color, marker="o", ms=2.5, zorder=3, label=f"{window}-day window", **look)
            ax[1].plot(shortfall[window].dropna(), color=color, marker="o", ms=2.5, **look)
            band = loss[window].drop(columns=BASE["mu_scale"]).dropna()
            if not band.empty:
                ax[0].fill_between(band.index, band.min(axis=1), band.max(axis=1), color=color, alpha=0.22, lw=0)
        ax[0].set_title("Persistence loss\n(% of perfect-foresight revenue)", loc="left", fontsize=8)
        ax[1].set_title("Rolling perfect foresight below the best\npossible plan (% of that plan's revenue)", loc="left", fontsize=8)
        handles, labels = ax[0].get_legend_handles_labels()
        fig.legend([*handles, Patch(color=GRID, alpha=0.3), Line2D([], [], color=DARK, lw=0.8, ls=":")],
                   [*labels, f"Water value × {scales[0]:g} to × {scales[-1]:g}", "Current pond"],
                   loc="outside lower center", ncols=3, frameon=False)
        pond_axes(ax, loss.index.max(), own_days)
        ax[0].set_ylim(0, None)
        ax[1].set_ylim(0, None)
        fig.savefig(path, dpi=300)
        plt.close(fig)


def plot_bias(plant, inputs, cases, path):
    """Each forecast's mean flow for the committed day as a share of the flow that arrived, a
    panel for each river that is forecast and a line for each forecast of the run that shares
    its first case's other settings. The line is the median over BIAS_DAYS days and the band
    the middle half of them. Dotted lines mark a change of the NWM version behind the forecast
    (not v2.2, a port of v2.1). Prints each forecast's median share and typical miss.
    """
    others = [c for c in SETTINGS if c != "forecast"]
    shown = cases[(cases[others] == cases[others].iloc[0]).all(axis=1) & cases["forecast"].isin(LABELS) & (cases["forecast"] != "perfect")]
    case = shown.iloc[0]
    days = pd.date_range(case["start"], case["end"], freq="D")
    lead_h = int(case["lead_h"])
    share = {f: day_ahead_share(plant, inputs, days, f, lead_h).replace([-np.inf, np.inf], np.nan) for f in LABELS if f in set(shown["forecast"])}
    changes = []
    if set(share) & set(NWM_FORECASTS):
        version = pd.Series(nwm_versions(plant, days - pd.Timedelta(hours=lead_h)), index=days).replace("v2.2", "v2.1")
        changes = days[(version != version.shift()).to_numpy()]
    rivers = {c["name"]: c for c in plant["inflow"]["components"]}
    names = list(next(iter(share.values())))

    fig, ax = plt.subplots(len(names), 1, figsize=(PAGE_WIDTH[0], 2.0 * len(names)), sharex=True, layout="constrained", squeeze=False)
    for a, name in zip(ax[:, 0], names):
        for f, shares in share.items():
            running = shares[name].rolling(BIAS_DAYS, center=True, min_periods=BIAS_DAYS // 3)
            a.fill_between(days, running.quantile(0.25), running.quantile(0.75), color=COLORS[f], alpha=0.2, lw=0)
            a.plot(days, running.median(), color=COLORS[f], lw=1.4, label=LABELS[f])
            print(f"\t{name}, {f}: median share {shares[name].median():.2f}, typical miss {100 * (shares[name] - 1).abs().median():.0f}%, "
                  f"within a quarter of the flow on {((shares[name] - 1).abs() < 0.25).mean():.0%} of days")
        a.axhline(1, color=DARK, lw=0.8)
        for day in changes:
            a.axvline(day, color=GRID, lw=0.8, ls=":")
        a.set_ylim(*BIAS_RANGE)
        a.set_title(f"{RIVERS.get(name, name.capitalize())}, USGS {rivers[name]['site']}")
        a.grid(color=SHADE, lw=0.5)
        a.set_axisbelow(True)
    for day in changes:
        ax[0, 0].annotate(version[day], (day, BIAS_RANGE[1]), xytext=(3, -2), textcoords="offset points", va="top", color=MUTED, fontsize=8)
    fig.supylabel(f"Forecast for the committed day over the flow that arrived\n({BIAS_DAYS}-day median, with the middle half of days)",
                  fontsize=8.5)
    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False)
    fig.savefig(path, dpi=600)
    plt.close(fig)


def draw_changes(table, marks, xlabel, sides, base_at=1.0, log=True):
    """A figure of one row for each change of `table`, under its theme and beside the base case's
    value (the table's index: theme, change, base case), with a mark for each column as `marks`
    give it: (column, marker, colour, size). The line at base_at is the base case. A row's marks
    are joined, a lone one to that line; a later mark within SAME_MULTIPLE of the first is drawn
    around it. `sides` name what lies left and right of the line. On a log scale the marks are
    multiples of the base case, and otherwise dollars.

    Outputs: (the figure, its axes, the row each theme's rows are centred on)
    """
    fig = plt.figure(figsize=(PAGE_WIDTH[0], 0.5 + 0.17 * (len(table) + 1.55 * table.index.get_level_values("theme").nunique())))
    below = 0.43 / fig.get_figheight()  # the share of the figure under the axes, for the scale and its label
    ax = fig.add_axes([0.47, below, 0.515, 0.99 - below])
    across, labels_at, notes_at = ax.get_yaxis_transform(), -0.335, -0.025  # right edges of the row labels and of the base case's values
    ax.axvline(base_at, color=GRID, lw=0.9, zorder=2)
    first = marks[0][0]
    y, middle = 0.0, {}
    for theme, changes in table.groupby(level="theme", sort=False):
        middle[theme] = y + (len(changes) + 1) / 2
        if y:
            ax.add_line(Line2D([-0.47 / 0.515 + 0.01, 1], [y - 0.7] * 2, transform=across, color=SHADE, lw=0.7, clip_on=False))
        ax.text(labels_at, y, theme, transform=across, ha="right", va="center", fontweight="bold", color=TEAL)
        for (_, change, base_label), values in changes.iterrows():
            y += 1
            joined = [base_at, values[first]] if len(marks) == 1 else list(values)
            ax.plot(joined, [y] * len(joined), color=GRID, lw=1.5, alpha=0.7, zorder=3, solid_capstyle="round")
            for column, marker, color, size in reversed(marks):
                around = abs(values[column] - values[first]) < SAME_MULTIPLE and column != first
                ax.plot(values[column], y, marker, ms=8 if around else size, color=color, mec="white", mew=0.7, zorder=4)
            ax.text(labels_at, y, change, transform=across, ha="right", va="center")
            ax.text(notes_at, y, base_label, transform=across, ha="right", va="center", color=MUTED, fontsize=8)
        y += 1.55
    ax.text(notes_at, 0, "base case", transform=across, ha="right", va="center", color=MUTED, fontsize=8, fontstyle="italic")
    ax.annotate(f"← {sides[0]}", (base_at, 0), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", color=MUTED)
    ax.annotate(f"{sides[1]} →", (base_at, 0), xytext=(6, 0), textcoords="offset points", ha="left", va="center", color=MUTED)
    ax.set_ylim(y - 1.05, -0.5)
    ax.set_yticks([])
    low, high = min(table.min().min(), base_at), max(table.max().max(), base_at)
    if log:
        ax.set_xscale("log")
        ax.set_xlim(low / 1.15, high * 1.15)
        ticks = [t for t in (0.25, 0.5, 1, 2, 3, 4, 8) if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
        ax.set_xticks(ticks, [f"{t:g}×" for t in ticks])
        ax.minorticks_off()
    else:
        ax.set_xlim(max(0, low - 0.08 * (high - low)), high + 0.08 * (high - low))
        ax.locator_params(axis="x", nbins=5)
        ax.xaxis.set_major_formatter(lambda value, _: f"${value:,.0f}")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=SHADE, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    return fig, ax, middle


def plot_tornado(runs, inputs, path, plant):
    """The persistence loss with one setting changed, as a multiple of the base case's loss at the
    same pond: a row for each change of SENSITIVITY and a mark for the pond of each run's first
    case. The base case is the first run's first persistence case; the cases are pooled from
    `runs`, so no run need hold every change. The legend sits beside the theme whose rows reach
    least far right. The table goes beside the figure.
    """
    pooled = pd.concat(runs).drop_duplicates(SETTINGS)
    pooled = pooled[pooled["forecast"] != "perfect"]
    base = runs[0][runs[0]["forecast"] == "persistence"].iloc[0]
    ponds = list(dict.fromkeys(run["storage_days"].iloc[0] for run in runs))
    mean_cfs = inputs.loc[base["start"]: base["end"]].mean(numeric_only=True)

    def case(pond, **change):
        found = pooled[(pooled[SETTINGS] == pd.Series({**base[SETTINGS], "storage_days": pond, **change})).all(axis=1)]
        if len(found) != 1:
            raise SystemExit(f"the runs hold {len(found)} cases with a pond of {pond:g} days and {change or 'the base settings'}")
        return found.iloc[0]

    def reads(setting, value):
        return LABELS[value] if setting == "forecast" else mean_cfs[value.split("+")].sum() / mean_cfs["inflow"] if setting == "forecast_components" else value

    rows = []
    for theme, changes in SENSITIVITY.items():
        for setting, values, label, base_label in changes:
            multiples = [max((case(pond, **{setting: v})["loss_usd"] / case(pond)["loss_usd"] for v in values), key=lambda m: abs(m - 1)) for pond in ponds]
            rows.append({"theme": theme, "change": label.format(reads(setting, values[0])), "base case": base_label.format(reads(setting, base[setting])),
                         **dict(zip(ponds, multiples))})
    table = pd.DataFrame(rows).set_index(["theme", "change", "base case"]).rename_axis(columns="storage_days")
    table.to_csv(path.with_suffix(".csv"))
    print(table.to_string(float_format=lambda x: f"{x:.2f}"))
    print("\tbase loss:", ", ".join(f"{case(pond)['loss_pct']:.2f}% at a pond of {pond:g} days" for pond in ponds))

    marks = list(zip(ponds, ("o", "D"), (NAVY, TEAL), (6, 5)))
    fig, ax, middle = draw_changes(table, marks, "Loss relative to base case", ("smaller loss", "larger loss"))
    names = [f"{plant['name'].capitalize()}'s pond" if abs(pond - plant["model"]["storage_days"]) < 1e-6 else f"{pond:g}-day pond" for pond in ponds]
    ax.legend([Line2D([], [], marker=marker, ls="", ms=size, color=color, mec="white") for _, marker, color, size in marks],
              [f"{name}, base {case(pond)['loss_pct']:.2f}%" for name, pond in zip(names, ponds)], loc="center right", frameon=False,
              bbox_to_anchor=(1, middle[table.max(axis=1).groupby(level="theme").max().idxmin()]), bbox_transform=ax.get_yaxis_transform(),
              handletextpad=0.1, labelspacing=0.2, borderaxespad=0.3)
    fig.savefig(path, dpi=600)
    plt.close(fig)


def release_design(case):
    """How a case's release days read: the days of a calendar, or the number chosen and over what."""
    if not case["release_pick"]:
        return " + ".join(day.capitalize() for day in case["release_on"].split("+"))
    weeks = case["release_period_weeks"]
    return f"{case['release_pick']} a " + ("season" if not weeks else "week" if weeks == 1 else f"{weeks} weeks")


def hindsight_frontier(alike, plants, inputs, daily, base, days_of_week):
    """Mean cost a year ($) of the N cheapest release days of each season, for N from 1 up, among
    the given days of the week: what choosing days could reach with every cost known. A day's cost
    is the revenue the base's calendar on that day of the week alone gives up within three days of
    it, under the base's forecast. None where `alike`, the cases that share the base's other
    settings, lack one of those calendars or the case with no releases."""
    like_base = (alike[["forecast", "release_pick", "release_cfs", "release_start_h", "release_length_h"]]
                 == base[["forecast", "release_pick", "release_cfs", "release_start_h", "release_length_h"]]).all(axis=1)
    calendars = alike[like_base].set_index("release_on")["case"]
    none = alike[(alike["forecast"] == base["forecast"]) & (alike["release_on"] == "none")]
    if none.empty or any(day not in calendars.index for day in days_of_week):
        return None
    plant = plants[base.name]
    earned = daily_adjusted_revenue(plant, inputs, daily.loc[none.index[0]])
    hours = pd.date_range(earned.index[0], earned.index[-1] + pd.Timedelta(hours=23), freq="h")
    costs = []
    for day in days_of_week:
        given_up = (earned - daily_adjusted_revenue(plant, inputs, daily.loc[calendars[day]])).rolling(7, center=True, min_periods=1).sum()
        on = release_schedule(plant, hours, [day], 1.0, 0, 1)
        costs.append(given_up[on.index[on > 0].normalize()])
    costs = pd.concat(costs)
    by_season = [season.sort_values().cumsum().to_numpy() for _, season in costs.groupby(costs.index.year)]
    whole = [season for season in by_season if len(season) >= 0.9 * max(map(len, by_season))]  # not the seasons the run cuts short
    return np.mean([season[:min(map(len, whole))] for season in whole], axis=0)


def release_cases(cases):
    """A run's cases as the release figures read them: with release_costs, the cost with each
    release missed counted at its value (cost_usd), and the years they cover. The base is the first
    case with releases under perfect foresight, and `alike` the cases that share its settings but
    for their releases and their forecast.

    Outputs: (alike, the base's row, years)
    """
    table = release_costs(cases)
    table["cost_usd"] = table["release_cost_usd"] + MISSED_RELEASE_USD * table["releases_missed"]
    base = table[(table["release_on"] != "none") & (table["forecast"] == "perfect")].iloc[0]
    held = [c for c in SETTINGS if c not in RELEASE and c != "forecast"]
    alike = table[(table[held] == base[held]).all(axis=1) & (table["release_on"] != "none")]
    return alike.assign(case=alike.index), base, base["solves"] / 365.25


def plot_release_cost(cases, plants, inputs, daily, path):
    """What releases cost a year, at the base's start hour. The table of release_costs for every
    release case is written beside the figure, and the hindsight costs beside that.

    Left, under perfect foresight, against how many are owed: a calendar that adds days of the
    week, days chosen over the season, and the cheapest days with the whole season known
    (hindsight_frontier).
    Right, at the base's number owed: the calendar, one a week with the day chosen, and that many
    chosen over the season. There is a bar for each forecast, with its missed releases at
    MISSED_RELEASE_USD on top.
    """
    alike, base, years = release_cases(cases)
    alike.drop(columns="case").to_csv(path.with_suffix(".csv"))
    plain = (alike[["release_cfs", "release_length_h"]] == base[["release_cfs", "release_length_h"]]).all(axis=1)
    usual = alike["release_psi"].isin([BASE["release_psi"], "none"]) & alike["release_notice_days"].isin([BASE["release_notice_days"], 0])
    shown = alike[plain & usual]
    season = shown[(shown["release_pick"] > 0) & (shown["release_period_weeks"] == 0)]
    among = season["release_on"].mode()[0] if len(season) else base["release_on"]
    adds_days = np.array([base["release_on"] in d.split("+") and set(d.split("+")) <= set(among.split("+")) for d in shown["release_on"]])
    designs = {"Fixed calendar": shown[(shown["release_pick"] == 0) & adds_days],
               "Days chosen over the season": season[season["release_on"] == among]}
    weekly = shown[(shown["release_pick"] > 0) & (shown["release_period_weeks"] == 1) & (shown["release_on"] == among)]
    frontier = hindsight_frontier(release_costs(cases).assign(case=cases.index), plants, inputs, daily, base, among.split("+"))
    if frontier is not None:
        pd.Series(frontier, index=pd.RangeIndex(1, len(frontier) + 1, name="releases_a_year"), name="cost_usd_a_year").to_csv(
            path.with_name(f"{path.stem}_hindsight.csv"))

    def line(ax, cases, origin, **look):
        cases = cases.sort_values("releases_owed")
        ax.plot([*([0] if origin else []), *cases["releases_owed"] / years], [*([0] if origin else []), *cases["cost_usd"] / years / 1e3],
                marker="o", ms=3, lw=1.6, **look)

    usual = {design: of[of["release_start_h"] == base["release_start_h"]] for design, of in designs.items()}
    weekly = weekly[weekly["release_start_h"] == base["release_start_h"]]
    chosen = usual["Days chosen over the season"]
    as_many = chosen[chosen["release_pick"] == chosen["release_pick"].iloc[(chosen["releases_owed"] - base["releases_owed"]).abs().argmin()]]
    groups = {"Fixed\ncalendar": alike[(alike[RELEASE] == base[RELEASE]).all(axis=1)], "One a week,\nthe day chosen": weekly,
              "Days chosen\nover the season": as_many}
    forecasts = [f for f in LABELS if f in set(shown["forecast"])]

    fig, (left, right) = plt.subplots(1, 2, figsize=(PAGE_WIDTH[0], 2.9), layout="constrained", sharey=True)
    for (design, of), style in zip(usual.items(), ["-", (0, (3, 2))]):
        line(left, of[of["forecast"] == "perfect"], design == "Fixed calendar", color=BLUE, ls=style, label=design)
    if frontier is not None:
        left.plot(range(1, len(frontier) + 1), frontier / 1e3, color=DARK, lw=1, ls=":", label="Cheapest days in hindsight\n(estimate)")
    left.set_title("Cost of releases under perfect foresight\n($ thousand a year)")
    left.set_xlabel("Releases owed a year")
    left.set_xlim(0)
    left.set_ylim(0)
    left.legend(frameon=False, loc="upper left", handlelength=2.4, borderaxespad=0.2, labelspacing=0.25)
    left.grid(color=SHADE, lw=0.5)

    width = 0.8 / len(forecasts)
    for i, forecast in enumerate(forecasts):
        of = [group[group["forecast"] == forecast] for group in groups.values()]
        at = [g + (i - (len(forecasts) - 1) / 2) * width for g, cases in enumerate(of) if len(cases)]
        paid = np.array([cases["release_cost_usd"].iloc[0] for cases in of if len(cases)]) / years / 1e3
        missed = np.array([MISSED_RELEASE_USD * cases["releases_missed"].iloc[0] for cases in of if len(cases)]) / years / 1e3
        right.bar(at, paid, 0.9 * width, color=COLORS[forecast], label=LABELS[forecast])
        right.bar(at, missed, 0.9 * width, bottom=paid, color=COLORS[forecast], alpha=0.4)
    right.set_xticks(range(len(groups)), list(groups))
    right.tick_params(axis="x", length=0)
    right.set_title(f"Cost of {as_many['releases_owed'].iloc[0] / years:.0f} releases a year by forecast\n($ thousand a year)")
    handles, labels = right.get_legend_handles_labels()
    right.legend([*handles, Patch(color=DARK, alpha=0.4, lw=0)], [*labels, f"Missed releases, at ${MISSED_RELEASE_USD:,} each"], frameon=False,
                 loc="upper right", borderaxespad=0.2, labelspacing=0.25)
    right.grid(axis="y", color=SHADE, lw=0.5)
    for a in (left, right):
        a.set_axisbelow(True)
    fig.savefig(path, dpi=600)
    plt.close(fig)


def plot_release_psi(cases, plants, inputs, daily, path):
    """The two rules for ψ against the number of releases owed a year, for days chosen over the
    season at the base's flow, start, length and notice.

    Left: what a rule costs, its cost under perfect foresight above that of the cheapest days with
    the season known (hindsight_frontier).
    Right: what a forecast is worth under each rule, the cost under persistence above that under
    perfect foresight, with a band of its standard error across the seasons the run holds from
    their start.
    """
    alike, base, years = release_cases(cases)
    same = ["release_cfs", "release_start_h", "release_length_h"]
    season = alike[(alike[same] == base[same]).all(axis=1) & (alike["release_pick"] > 0) & (alike["release_period_weeks"] == 0)
                   & (alike["release_notice_days"] == BASE["release_notice_days"])]
    among = season["release_on"].mode()[0]
    season = season[season["release_on"] == among]
    table = release_costs(cases).assign(case=cases.index)
    frontier = hindsight_frontier(table, plants, inputs, daily, base, among.split("+"))
    best = pd.Series(frontier, index=range(1, len(frontier) + 1))
    first_season = pd.Timestamp(f"{pd.Timestamp(base['start']).year}-{plants[base.name]['recreation']['season'][0]}")

    def by_season(case):  # storage-adjusted revenue in each season the run holds from its start
        earned = daily_adjusted_revenue(plants[case], inputs, daily.loc[case])
        earned = earned[earned.index.year > first_season.year - (pd.Timestamp(base["start"]) <= first_season)]
        return earned.groupby(earned.index.year).sum()

    held = [c for c in SETTINGS if c not in RELEASE and c != "forecast"]
    none = {f: by_season(table[(table[held] == base[held]).all(axis=1) & (table["release_on"] == "none") & (table["forecast"] == f)].index[0])
            for f in ("perfect", "persistence")}
    picks = sorted(season["release_pick"].unique())
    owed = season.groupby("release_pick")["releases_owed"].first() / years
    looks = {"ratio": ("Ratio", BLUE), "mean": ("Mean", ORANGE)}

    with plt.rc_context({"font.size": 8}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(PAGE_WIDTH[0], 3.6), layout="constrained", sharey=True)
        for rule, (label, color) in looks.items():
            of = season[season["release_psi"] == rule].set_index(["release_pick", "forecast"])
            if of.empty:
                continue
            cost = {f: {n: none[f] - by_season(of.at[(n, f), "case"]) for n in picks if (n, f) in of.index} for f in ("perfect", "persistence")}
            shown = [n for n in picks if n in cost["perfect"] and n in cost["persistence"]]
            left.plot(owed[shown], [(cost["perfect"][n].mean() - best[n]) / 1e3 for n in shown], color=color, lw=1.6, marker="o", ms=3, label=label)
            worth = pd.DataFrame({n: (cost["persistence"][n] - cost["perfect"][n]) / 1e3 for n in shown})
            error = worth.std() / np.sqrt(len(worth))
            right.fill_between(owed[shown], worth.mean() - error, worth.mean() + error, color=color, alpha=0.2, lw=0)
            right.plot(owed[shown], worth.mean(), color=color, lw=1.6, marker="o", ms=3)
        left.set_title("Perfect foresight above the cheapest days,\nthe season known", loc="left", fontsize=8)
        right.set_title("Persistence above perfect foresight", loc="left", fontsize=8)
        left.set_ylabel("$ thousand a year")
        for a in (left, right):
            a.axhline(0, color=DARK, lw=0.6)
            a.set_xlabel("Releases owed a year")
            a.set_xlim(0)
            a.grid(alpha=0.25)
            a.spines[["top", "right"]].set_visible(False)
        handles, labels = left.get_legend_handles_labels()
        fig.legend([*handles, Patch(color=GRID, alpha=0.3, lw=0)], [*labels, "± a standard error across seasons"], loc="outside lower center", ncols=3,
                   frameon=False, title="ψ, the value of a release made now")
        fig.savefig(path, dpi=300)
        plt.close(fig)


def plot_release_terms(cases, path):
    """The cost of one release delivered for each case that changes the base (release_cases) in
    one of RELEASE_TERMS under the base's forecast, a row for each change (draw_changes), the
    dearest of a term first. Days chosen are one a week and the season's usual number in the
    run, among the days most often chosen from, at the base case's notice and ψ."""
    alike, base, _ = release_cases(cases)
    alike = alike[alike["forecast"] == base["forecast"]]
    chosen = alike[(alike["release_pick"] > 0) & (alike["release_psi"] == BASE["release_psi"])
                   & (alike["release_notice_days"] == BASE["release_notice_days"]) & alike["release_period_weeks"].isin([0, 1])]
    among = chosen["release_on"].mode()[0] if len(chosen) else base["release_on"]
    chosen = chosen[chosen["release_pick"].isin([1, chosen.loc[chosen["release_period_weeks"] == 0, "release_pick"].mode().get(0, 1)])]
    terms = {term: (theme, *reads) for theme, of_theme in RELEASE_TERMS.items() for term, reads in of_theme.items()}
    rows = []
    for case, settings in alike.drop(index=base.name).iterrows():
        changed = [c for c in terms if settings[c] != base[c] and not (c == "release_on" and settings["release_pick"])]
        if len(changed) != 1 or (settings["release_pick"] and (case not in chosen.index or settings["release_on"] != among)):
            continue
        term = changed[0]
        theme, title, reads = terms[term]
        designed = term in ("release_on", "release_pick")
        rows.append({"theme": theme, "change": f"{title}: {release_design(settings) if designed else reads.format(settings[term])}",
                     "base case": "none" if term == "release_pick" else release_design(base) if designed else reads.format(base[term]),
                     "term": list(terms).index(term), "usd": settings["release_usd_each"]})
    table = pd.DataFrame(rows).sort_values(["term", "usd"], ascending=[True, False]).set_index(["theme", "change", "base case"])[["usd"]]
    fig, _, _ = draw_changes(table, [("usd", "o", NAVY, 6)], f"Cost of a release delivered (${base['release_usd_each']:,.0f} on the base calendar)",
                             ("cheaper", "costlier"), base_at=base["release_usd_each"], log=False)
    fig.savefig(path, dpi=600)
    plt.close(fig)


FIGURES = {"hourly": (plot_hourly, "hourly", ".png"), "years": (table_years, "daily", ".csv"), "rules": (table_rules, "hourly", ".csv"),
           "runs": (table_runs, None, ".csv"), "segments": (table_segments, "daily", ".csv"),
           "storms": (table_storms, "daily", ".csv"), "around": (table_around, "daily", ".csv"), "pond": (plot_pond, None, ".png"),
           "sweep": (plot_sweep, None, ".png"), "peaks": (plot_peaks, None, ".png"), "tornado": (plot_tornado, None, ".png"),
           "window": (plot_window, None, ".png"), "bias": (plot_bias, None, ".png"), "cost": (plot_release_cost, "daily", ".png"),
           "psi": (plot_release_psi, "daily", ".png"), "terms": (plot_release_terms, None, ".png")}


if __name__ == "__main__":
    main()
