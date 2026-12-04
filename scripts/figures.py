"""Draw a figure or build a table from a run in results/.

    hourly    price, natural inflow, outflow and pond level by hour, one line per forecast (a run
              made with --hourly). --days cuts a few days from a longer run, --forecast names
              the forecasts drawn, and --storm-scale draws the cases on a river with its storms
              scaled, over the inflow as observed
    daily     inflow by day, and the loss adding up over the run with the part in storm windows
    months    by month of the year: mean inflow, the loss in dollars with the part in storm windows,
              and the loss as a share of the month's revenue, each with every water year's value
    years     loss against perfect foresight by water year, with the part on storm days (a table)
    segments  loss against perfect foresight for every case of the run, over the whole period and
              split by water year, kind of day, season and, in a run with NWM, model version (a table)
    around    mean loss by day around a storm, for a few pond sizes (a table)
    storms    loss against perfect foresight by storm window, for every case of the run (a table)
    sweep     loss against pond size: over all days, for each period, and the all-days loss
              stacked by period; with the segments table it is drawn from. --split storm shows
              the storm windows as one period, in a file of its own. --by names a setting the
              run also varies and draws a line for each of its values, in the panels of --panels
    tornado   loss for each case of the run that changes its first case, one row per setting changed
    window    what a planning window costs against pond size, a line per window: the persistence
              loss, with the band a scaled water value spans, and rolling perfect foresight's
              shortfall from one LP over the whole period
    bias      each forecast's flow for the committed day as a share of what arrived, for each river
              that is forecast
    releases  what recreational releases cost against how many are owed a year, a missed one
              counted at its value, for a calendar and for days chosen over the season: by start
              hour under perfect foresight, and by forecast. With the table it is drawn from
    release_psi      the two rules for ψ against the number of releases owed: what each costs above
              the best possible, and what the forecast is worth under each
    release_months   by month of the season, the releases a year due in each case of a run made
              with --hourly, with the table of those due and delivered
    release_tornado  the cost of a release for each case that changes the first release case in
              one way, one row per setting changed
    release_sweep    releases against pond size: what owing them adds to the persistence loss with
              missed releases counted, a line for each way release days are set, and the share
              of releases delivered

hourly, daily, months and years use only the cases that share the first case's settings (other
than the forecast).
"""

import argparse

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from hydro.forecasts import NWM_FORECASTS, day_ahead_share, nwm_versions
from hydro.inputs import forecast_columns, lone_storm_peaks, mean_inflow, storm_cutoff, storm_days, storms, water_year
from hydro.plant import load_plant
from hydro.releases import release_schedule
from hydro.results import (RELEASE, SETTINGS, daily_adjusted_revenue, loss_by_day, mean_around, paired_cases, read_cases, release_costs,
                           segment_losses, storm_losses)
from hydro.settings import BASE, MISSED_RELEASE_USD, RESULTS
from hydro.simulate import WHOLE_PERIOD, inputs_for_run

BLUE, ORANGE, AQUA, RUST = "#2a78d6", "#eb6834", "#1baf7a", "#a8421a"
DARK, GRID, SHADE = "#52514e", "#8a8984", "#e6e5e1"
COLORS = {"perfect": BLUE, "persistence": ORANGE, "nwm": AQUA, "nwm-shifted": "#8a5cd0"}
LABELS = {"perfect": "Perfect / actual", "persistence": "Persistence", "nwm": "NWM", "nwm-shifted": "NWM, shifted to the gauge"}
ALL_DAYS = "all days"
# How a line reads in the legend for each setting a sweep can draw lines by.
BY_LABELS = {"storm_scale": "Storms × {:g}", "spring_storm_scale": "Spring storms × {:g}", "error_scale": "Forecast error × {:g}"}
# The periods a sweep can show, by the split of segment_losses they come from: each one's label and colour.
SWEEP_PERIODS = {
    "period": {"other days": ("Other days", GRID), "storms Jun-Feb": ("Storm windows, June–February", RUST),
               "storms Mar-May": ("Storm windows, March–May", BLUE)},
    "storm": {"other days": ("Other days", GRID), "storm windows": ("Storm windows", RUST)},
}
# Around a storm: the pond sizes shown (days of mean inflow; None is the plant's own), and the days
# before and after the day of peak flow.
AROUND_PONDS = (0.1, None, 5.0)
AROUND_DAYS = (3, 6)
# The settings a tornado shows, top to bottom, each with its row title and how a value of it reads.
ROWS = {"forecast_components": ("Inflow that is forecast", "{:.0%}"), "lead_h": ("Schedule fixed ahead", "{} h"),
        "known_days": ("Dam releases known", "{} d"), "forecast_days": ("Forecast covers", "{} d"),
        "price_days": ("Prices known", "{} d"), "settlement": ("Settlement", "{}"),
        "window_days": ("Planning window", "{} d"), "mu_scale": ("Water value μ", "× {:g}")}
# The settings a release tornado shows, top to bottom, each with its row title and how a value of it reads.
RELEASE_ROWS = {"release_start_h": ("Start", "{:02.0f}:00"), "release_cfs": ("Flow", "{:,.0f} cfs"), "release_length_h": ("Length", "{:.0f} h"),
                "release_on": ("Day", "{}"), "release_pick": ("Days chosen", "{}"), "forecast": ("Forecast", "{}")}
TORNADO_SAME = 0.01  # points of loss within which a case counts as leaving the loss where it was
BIAS_DAYS = 31  # days in the running median of a forecast's share of the flow that arrived
BIAS_RANGE = (0, 2)  # the shares that figure shows
PAGE_WIDTH = (6.5, 5.0)  # inches: full text width of the report; vertical space is the constraint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("figure", choices=FIGURES)
    ap.add_argument("--name", nargs="+", default=["scratch"], help="the run to draw from; a tornado takes several, a panel each")
    ap.add_argument("--split", choices=SWEEP_PERIODS, default="period",
                    help="the periods a sweep shows: storm windows by season beside the other days, or (storm) as one")
    ap.add_argument("--by", choices=SETTINGS, help="a setting a sweep's run also varies: a line for each of its values")
    ap.add_argument("--panels", nargs="+", default=[ALL_DAYS], choices=[ALL_DAYS, *{p for s in SWEEP_PERIODS.values() for p in s}],
                    help="with --by, the days each panel shows: all of them, or a period of the split")
    ap.add_argument("--stacked", action="store_true",
                    help="a sweep as one panel, the all-days loss stacked by the period it falls in, in a file of its own")
    ap.add_argument("--days", nargs=2, metavar=("FIRST", "LAST"),
                    help="the days an hourly figure shows, cut from a longer run, in a file named for the first; all of the run if left out")
    ap.add_argument("--forecast", nargs="+", choices=LABELS,
                    help="the forecasts an hourly or a release figure shows; all of the run's if left out")
    ap.add_argument("--storm-scale", type=float,
                    help="an hourly figure of the run's cases at this storm scale, with the inflow as observed under theirs")
    args = ap.parse_args()

    draw, rows_per, ending = FIGURES[args.figure]
    name = args.name[0]
    cases = read_cases(RESULTS / f"{name}.csv")
    time = {"hourly": "t", "daily": "day"}[rows_per]
    rows = pd.read_csv(RESULTS / f"{name}_{rows_per}.csv", index_col=["case", time], parse_dates=[time])

    inflow_cfs = mean_inflow(load_plant(args.config))
    own = load_plant(args.config, mean_inflow_cfs=inflow_cfs)
    # Each case's pond on the observed river, whatever river it was run on: storm windows are judged on that one.
    plants = {case: load_plant(args.config, days, inflow_cfs) for case, days in cases["storage_days"].items()}
    inputs = inputs_for_run(own, cases["start"].min(), cases["end"].max(), cases["window_days"].max(), cases["lead_h"].max())
    path = RESULTS / f"{name}_{args.figure}{ending}"

    if args.figure.startswith("release") and args.forecast:
        cases = cases[cases["forecast"].isin(args.forecast)]
    if args.figure in ("segments", "storms", "releases", "release_psi", "release_months"):
        draw(cases, plants, inputs, rows, path)
    elif args.figure == "tornado":
        draw([read_cases(RESULTS / f"{n}.csv") for n in args.name], inputs, path)
    elif args.figure == "window":
        draw(cases, path, own["model"]["storage_days"])
    elif args.figure == "release_sweep":
        draw(cases, own, path)
    elif args.figure == "release_tornado":
        draw(cases, path)
    elif args.figure == "bias":
        draw(own, inputs, cases, path)
    elif args.figure == "around":
        draw(cases, plants, inputs, rows, path, own["model"]["storage_days"])
    elif args.figure == "sweep":
        if args.split != ap.get_default("split"):
            path = path.with_stem(f"{path.stem}_{args.split}")
        if args.by:
            path = path.with_stem(f"{path.stem}_{args.by}")
            plot_sweep_by(cases, plants, inputs, rows, path, RESULTS / f"{name}_segments.csv", own["model"]["storage_days"],
                          args.split, args.by, args.panels)
        else:
            if args.stacked:
                path = path.with_stem(f"{path.stem}_stacked")
            draw(cases, plants, inputs, rows, path, RESULTS / f"{name}_segments.csv", own["model"]["storage_days"], args.split,
                 args.stacked)
    elif args.figure == "hourly":
        others = [c for c in SETTINGS if c not in ("forecast", "storm_scale")]
        first = cases.iloc[0]
        hours = slice(None) if args.days is None else slice(pd.Timestamp(args.days[0]), pd.Timestamp(args.days[1]) + pd.Timedelta(hours=23))

        def runs_at(storm_scale):  # the run's cases on the river with its storms at this scale, in the legend's order
            at = (cases[others] == first[others]).all(axis=1) & (cases["storm_scale"] == storm_scale)
            return {f: rows.loc[case].loc[hours] for f in args.forecast or LABELS for case in cases.index[at & (cases["forecast"] == f)]}

        scale = first["storm_scale"] if args.storm_scale is None else args.storm_scale
        runs = runs_at(scale)
        observed = runs_at(1.0).get("perfect") if scale != 1 else None
        if "perfect" not in runs:
            raise SystemExit("the run has no perfect-foresight case to compare against")
        if args.days:
            path = path.with_stem(f"{path.stem}_{args.days[0]}")
        if observed is not None:
            path = path.with_stem(f"{path.stem}_storms_x{scale:g}")
        draw(plants[cases.index[0]], inputs, runs, path, observed)
    else:
        others = [c for c in SETTINGS if c != "forecast"]
        shown = cases.index[(cases[others] == cases[others].iloc[0]).all(axis=1) & (cases["forecast"] != WHOLE_PERIOD)]
        runs = {cases.at[case, "forecast"]: rows.loc[case] for case in shown}
        if "perfect" not in runs:
            raise SystemExit("the run has no perfect-foresight case to compare against")
        draw(plants[shown[0]], inputs, runs, path)
    print(f"\twrote {path.relative_to(RESULTS.parent)}")


def plot_hourly(plant, inputs, runs, path, observed=None):
    """Blue is perfect foresight throughout: in the inflow panel it is the actual inflow, and the
    dashed lines are the forecasts each method made when that day's schedule was fixed.
    The inflow panel shows only the forecast (natural) part: known components such as upstream
    releases are identical in every case, so subtracting them isolates the forecast error.
    Where the runs are on a river with its storms scaled, `observed` is perfect foresight on the
    observed river, and its inflow is drawn in grey under theirs.
    """
    perfect = runs["perfect"]
    t = perfect.index
    known = inputs.loc[t, [c["name"] for c in plant["inflow"]["components"] if not c["forecast"]]].sum(axis=1)
    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(4, 1, figsize=PAGE_WIDTH, sharex=True, layout="constrained")

        for a in ax:
            for h in t[perfect["release_flow"] > 0]:
                a.axvspan(h, h + pd.Timedelta(hours=1), color=SHADE, lw=0)

        ax[0].plot(t, perfect["lmp_da"], color=DARK, lw=1, drawstyle="steps-post")
        ax[0].set_ylabel("Day-ahead\nprice ($/MWh)")

        if observed is not None:
            ax[1].plot(t, observed["inflow"] - known, color=GRID, lw=1.1, drawstyle="steps-post")
        ax[1].plot(t, perfect["inflow"] - known, color=BLUE, lw=1.3, drawstyle="steps-post")
        for f, h in runs.items():
            if f != "perfect":
                ax[1].plot(t, h["inflow_fc"] - known, color=COLORS[f], lw=1.3, ls="--", drawstyle="steps-post")
        ax[1].set_ylabel("Natural\ninflow (cfs)")

        for f, h in runs.items():
            ax[2].plot(t, h["q"] + h["s"], color=COLORS[f], lw=1, drawstyle="steps-post")
        ax[2].set_ylabel("Outflow\n(cfs)")

        for level_ft in plant["reservoir"]["band_ft"]:
            ax[3].axhline(level_ft, color=GRID, lw=0.8, ls=":")
        for f, h in runs.items():
            ax[3].plot(t, h["elev_ft"], color=COLORS[f], lw=1.3)
            if h["forced"].any():
                ax[3].scatter(t[h["forced"]], h["elev_ft"][h["forced"]], color=COLORS[f], s=9, zorder=3)
        ax[3].set_ylabel("Pond\nlevel (ft)")

        ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
        ax[3].set_xlim(t[0], t[-1] + pd.Timedelta(hours=1))
        for a in ax:
            a.grid(alpha=0.2)
            a.spines[["top", "right"]].set_visible(False)
        fig.align_ylabels(ax)

        key = [(Line2D([], [], color=COLORS[f], lw=1.3), LABELS[f]) for f in runs]
        if observed is not None:
            key.append((Line2D([], [], color=GRID, lw=1.1), "Inflow as observed"))
        if (perfect["release_flow"] > 0).any():
            key.append((Patch(color=SHADE), "Rec. release"))
        key += [(Line2D([], [], color=GRID, lw=0.8, ls=":"), "Pond band"), (Line2D([], [], color=GRID, marker="o", ms=3.5, ls=""), "Forced deviation")]
        fig.legend(*zip(*key), loc="outside upper center", ncol=-(-len(key) // 2) if len(key) > 5 else len(key), frameon=False,
                   handlelength=1.4, handletextpad=0.5, columnspacing=1.0)
        fig.savefig(path, dpi=300)
        plt.close(fig)


def plot_daily(plant, inputs, runs, path):
    """The run as a time series, storm windows shaded. Top: inflow by day, with the part a forecast
    must predict and the turbine capacity. Bottom: each forecast's loss against perfect foresight
    adding up over the run, and dashed the part of it that falls in storm windows; the gap
    between the two is the other days.
    """
    perfect = runs["perfect"]
    days = perfect.index
    daily = inputs.resample("D").mean(numeric_only=True).reindex(days)
    storm = storm_days(plant, inputs).reindex(days, fill_value=False)
    edges = storm.astype(int).diff().fillna(int(storm.iloc[0]))
    windows = zip(days[edges == 1], [*days[edges == -1], days[-1] + pd.Timedelta(days=1)])

    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(2, 1, figsize=(PAGE_WIDTH[0], 4.4), sharex=True, layout="constrained")
        for first, after in windows:
            for a in ax:
                a.axvspan(first, after, color=SHADE, lw=0)
        ax[0].plot(days, daily["inflow"] / 1e3, color=GRID, lw=0.7, label="Inflow")
        ax[0].plot(days, daily[forecast_columns(plant)].sum(axis=1) / 1e3, color=BLUE, lw=0.7, label="Of which forecast")
        ax[0].axhline(plant["model"]["q_max"] / 1e3, color=DARK, lw=0.8, ls=":", label="Turbine capacity")
        ax[0].set_ylabel("Daily mean flow\n(thousand cfs)")
        ax[0].legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3, frameon=False)
        for forecast, other in runs.items():
            if forecast == "perfect":
                continue
            loss = loss_by_day(plant, inputs, perfect, other)["loss_usd"] / 1e3
            ax[1].plot(days, loss.cumsum(), color=COLORS[forecast], lw=1.4, label=f"{LABELS[forecast]}: all days")
            ax[1].plot(days, loss.where(storm, 0.0).cumsum(), color=COLORS[forecast], lw=1, ls="--", label="in storm windows")
        ax[1].set_ylabel("Loss so far\n($ thousand)")
        ax[1].legend(loc="upper left", frameon=False)
        ax[1].set_xlim(days[0], days[-1])
        for a in ax:
            a.grid(alpha=0.2)
            a.spines[["top", "right"]].set_visible(False)
        fig.legend([Patch(color=SHADE)], ["Storm window"], loc="outside lower center", frameon=False)
        fig.savefig(path, dpi=300)
        plt.close(fig)


def plot_months(plant, inputs, runs, path):
    """The year's shape, from the run's first month on, for the first forecast that is not perfect.
    Top: mean inflow, with the part a forecast must predict and the turbine capacity. Middle: the
    loss that falls in the month, a mean over the water years, split into storm windows and other
    days. Bottom: that loss as a share of the month's perfect-foresight revenue, pooled over the
    years. A dash marks each water year's own value.
    """
    perfect = runs["perfect"]
    forecast = next(f for f in runs if f != "perfect")
    by_day = loss_by_day(plant, inputs, perfect, runs[forecast])
    days = by_day.index
    storm = storm_days(plant, inputs).reindex(days, fill_value=False)
    order = [(days[0].month + i - 1) % 12 + 1 for i in range(12)]
    by_year_and_month = [water_year(days), days.month]
    loss = by_day["loss_usd"].groupby(by_year_and_month).sum().unstack()[order] / 1e3
    in_storms = by_day["loss_usd"].where(storm, 0.0).groupby(by_year_and_month).sum().unstack()[order] / 1e3
    revenue = by_day["perfect_usd"].groupby(by_year_and_month).sum().unstack()[order] / 1e3
    flows = inputs.loc[days[0]: days[-1] + pd.Timedelta(hours=23)]
    by_month = flows.groupby(flows.index.month)
    x = range(12)

    def each_year(a, values):
        for i, month in enumerate(order):
            a.plot([i] * len(values), values[month], ls="", marker="_", ms=7, color=DARK, alpha=0.6,
                   label="Each water year" if i == 0 else None)

    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(3, 1, figsize=(PAGE_WIDTH[0], 5.6), sharex=True, layout="constrained", height_ratios=[1, 1.4, 1.4])
        ax[0].bar(x, by_month["inflow"].mean()[order] / 1e3, color=GRID, width=0.7, label="Inflow")
        ax[0].bar(x, by_month[forecast_columns(plant)].mean().sum(axis=1)[order] / 1e3, color=BLUE, width=0.7, label="Of which forecast")
        ax[0].axhline(plant["model"]["q_max"] / 1e3, color=DARK, lw=0.8, ls=":", label="Turbine capacity")
        ax[0].set_ylabel("Mean flow\n(thousand cfs)")
        ax[0].legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3, frameon=False)

        other = (loss - in_storms).mean()
        ax[1].bar(x, other, color=GRID, width=0.7, label="Other days")
        ax[1].bar(x, in_storms.mean(), bottom=other, color=RUST, width=0.7, label="Storm windows")
        each_year(ax[1], loss)
        ax[1].set_ylabel(f"{LABELS[forecast]} loss in the month\n($ thousand, mean of the years)")
        ax[1].legend(loc="upper right", ncols=3, frameon=False)

        ax[2].bar(x, 100 * loss.sum() / revenue.sum(), color=COLORS[forecast], width=0.7)
        each_year(ax[2], 100 * loss / revenue)
        ax[2].set_ylabel("Loss in the month\n(% of its revenue)")
        ax[2].set_xticks(x, [pd.Timestamp(2001, month, 1).strftime("%b") for month in order])
        for a in ax:
            a.axhline(0, color=DARK, lw=0.6)
            a.grid(axis="y", alpha=0.2)
            a.spines[["top", "right"]].set_visible(False)
        fig.savefig(path, dpi=300)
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
    for f, t in table[table["water_year"] != "all"].groupby("forecast"):
        print(f"\t{f}: mean loss {t['loss_usd'].mean():,.0f} $ a year; "
              f"{t['loss_pct'].min():.2f}% to {t['loss_pct'].max():.2f}% by water year")


def table_segments(cases, plants, inputs, daily, path):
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


def plot_sweep(cases, plants, inputs, daily, path, segments_path, own_days, split, stacked):
    """Persistence loss against pond size, for the cases that share the first one's other settings;
    the run's other settings are left to its tables.
    Left: all days, as a share of perfect-foresight revenue (the period scored as one), with the
    range across water years (each scored at its own μ).
    Right: each period of SWEEP_PERIODS[split], as a share of that period's own revenue.
    `stacked` draws one panel in their place: the all-days loss, stacked by the period it falls in.
    The dotted line is the plant's own pond, of own_days days. The panels start at no loss: what
    falls below it, a period in which persistence comes out ahead, is not drawn. The segments
    table goes to segments_path.
    """
    table = segment_losses(cases, plants, inputs, daily)
    table.to_csv(segments_path, index=False)
    fixed = [c for c in SETTINGS if c != "storage_days"]
    first = table.iloc[0][fixed]
    rows = table[(table[fixed] == first).all(axis=1)]
    whole = cases[(cases[fixed] == first).all(axis=1)].set_index("storage_days")["loss_pct"].sort_index()
    years = rows[rows["split"] == "water_year"].pivot(index="storage_days", columns="segment", values="loss_pct")
    by_period = rows[rows["split"] == split]
    own = by_period.pivot(index="storage_days", columns="segment", values="loss_pct")

    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(1, 1 if stacked else 2, figsize=(3.6 if stacked else PAGE_WIDTH[0], 3.8), layout="constrained",
                               squeeze=False)
        ax = ax[0]
        if stacked:
            usd = by_period.pivot(index="storage_days", columns="segment", values="loss_usd")
            part = usd.div(usd.sum(axis=1), axis=0).mul(whole, axis=0).clip(lower=0)  # each period's part of the all-days loss
            below = pd.Series(0.0, index=part.index)
            for period, (label, color) in SWEEP_PERIODS[split].items():
                ax[0].fill_between(part.index, below, below + part[period], color=color, alpha=0.6, lw=0, label=label)
                below = below + part[period]
            ax[0].set_title("All days, by the period the loss falls in\n(% of perfect-foresight revenue)", loc="left", fontsize=8)
        else:
            ax[0].fill_between(years.index, years.min(axis=1), years.max(axis=1), color=ORANGE, alpha=0.15, lw=0,
                               label="Range across water years")
            ax[0].plot(whole, color=ORANGE, lw=2, marker="o", ms=2.5, label="All water years")
            ax[0].set_title("All days\n(% of perfect-foresight revenue)", loc="left", fontsize=8)
            for period, (label, color) in SWEEP_PERIODS[split].items():
                ax[1].plot(own[period], color=color, lw=1.6, marker="o", ms=2, label=label)
            ax[1].set_title("Each period\n(% of that period's revenue)", loc="left", fontsize=8)
        ax[0].set_ylabel("Persistence loss (%)")
        handles, labels = zip(*(a.get_legend_handles_labels() for a in ax))
        fig.legend([*sum(handles, []), Line2D([], [], color=DARK, lw=0.8, ls=":")], [*sum(labels, []), "Current pond"],
                   loc="outside lower center", ncols=2 if stacked else 3, frameon=False)

        pond_axes(ax, whole.index.max(), own_days)
        for a in ax:
            a.set_ylim(bottom=0)
        fig.savefig(path, dpi=300)
        plt.close(fig)


def pond_axes(ax, largest_days, own_days):
    """Each of ax as a sweep's panel: pond size across, from none to just past largest_days. The
    axis is even up to 0.02 days, which makes room for a plant with no pond, and from there in
    even steps per factor of ten, with a gridline at 1, 2 and 5 of each; a dotted line at the
    plant's own pond, of own_days days."""
    ticks = [t for t in (0, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if t <= largest_days]
    for a in ax:
        a.set_xscale("symlog", linthresh=0.02, linscale=0.35)
        a.set_xticks(ticks, [f"{t:g}" for t in ticks])
        a.tick_params(axis="x", labelsize=7)  # thirteen labels across half a page
        a.set_xlim(0, 1.15 * largest_days)
        a.minorticks_off()
        a.set_xlabel("Storage (days of mean inflow)")
        a.axvline(own_days, color=DARK, lw=0.8, ls=":")
        a.axhline(0, color=DARK, lw=0.6)
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)


def plot_sweep_by(cases, plants, inputs, daily, path, segments_path, own_days, split, by, shown):
    """Persistence loss against pond size with a line for each value of the setting `by`, among the
    cases that share the first one's other settings. A panel for each of `shown`: ALL_DAYS, or a
    period of SWEEP_PERIODS[split], in the measure and colour plot_sweep gives it. The base-case
    value's line is drawn as plot_sweep draws it; a smaller value's is lighter and a larger one's
    darker. By forecast, each forecast's loss is a line in that forecast's own colour. The panels
    start at no loss, as plot_sweep's do. The segments table goes to segments_path.
    """
    table = segment_losses(cases, plants, inputs, daily)
    table.to_csv(segments_path, index=False)
    fixed = [c for c in SETTINGS if c not in ("storage_days", by)]
    first = table.iloc[0][fixed]
    rows = table[(table[fixed] == first).all(axis=1)]
    looks = {ALL_DAYS: ("All days\n(% of perfect-foresight revenue)", ORANGE)}
    looks |= {period: (f"{label}\n(% of that period's revenue)", color) for period, (label, color) in SWEEP_PERIODS[split].items()}
    by_forecast = by == "forecast"
    values = [f for f in LABELS if f in set(rows[by])] if by_forecast else sorted(rows[by].unique())
    steps = [0 if by_forecast else sum(v > BASE[by] for v in values[:i + 1]) - sum(v < BASE[by] for v in values[i:])
             for i in range(len(values))]

    def shade(color, step):  # towards white below the base case's value, towards black above it
        rgb, end = mcolors.to_rgb(color), (0.0 if step > 0 else 1.0)
        mix = 0.75 * abs(step) / max(max(steps), -min(steps), 1)
        return tuple(c + mix * (end - c) for c in rgb)

    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(1, len(shown), figsize=(min(PAGE_WIDTH[0], 3.6 * len(shown)), 3.8), layout="constrained",
                               squeeze=False)
        for a, days in zip(ax[0], shown):
            title, color = looks[days]
            part = rows[rows["split"] == "all"] if days == ALL_DAYS else rows[(rows["split"] == split) & (rows["segment"] == days)]
            lines = part.pivot(index="storage_days", columns=by, values="loss_pct")
            for value, step in zip(values, steps):
                a.plot(lines[value].dropna(), color=COLORS[value] if by_forecast else shade(color, step), lw=1.6, marker="o",
                       ms=2, zorder=3 - abs(step), label=LABELS[value] if by_forecast else BY_LABELS.get(by, by + " {:g}").format(value))
            a.set_title(title, loc="left", fontsize=8)
        ax[0, 0].set_ylabel("Loss (%)" if by_forecast else "Persistence loss (%)")
        handles, labels = ax[0, 0].get_legend_handles_labels()
        fig.legend([*handles, Line2D([], [], color=DARK, lw=0.8, ls=":")], [*labels, "Current pond"], loc="outside lower center",
                   ncols=2 if len(shown) == 1 else 3, frameon=False)
        pond_axes(ax[0], rows["storage_days"].max(), own_days)
        for a in ax[0]:
            a.set_ylim(bottom=0)
        fig.savefig(path, dpi=300)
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

    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(len(names), 1, figsize=(PAGE_WIDTH[0], 2.3 * len(names)), sharex=True, layout="constrained", squeeze=False)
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
            a.set_title(f"{name.capitalize()} (USGS {rivers[name]['site']})", loc="left", fontsize=8)
            a.grid(alpha=0.2)
            a.spines[["top", "right"]].set_visible(False)
        for day in changes:
            ax[0, 0].annotate(version[day], (day, BIAS_RANGE[1]), xytext=(3, -2), textcoords="offset points", va="top", color=DARK)
        fig.supylabel(f"Forecast for the committed day over the flow that arrived\n({BIAS_DAYS}-day median, with the middle half of days)",
                      fontsize=8)
        handles, labels = ax[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False)
        fig.savefig(path, dpi=300)
        plt.close(fig)


def tornado_cases(cases, inputs):
    """The persistence cases of a run as a tornado reads them. The first is the base. Every other
    sits in the row of the first setting of ROWS it changes, with a label that gives its value
    there and names any other setting it changes; the components forecast read as their share of
    mean inflow.

    Outputs: (the base's case number, table of row and label per other case in ascending order of
             the setting, title per row with the base's value)
    """
    shown = cases[cases["forecast"] == "persistence"]
    held = [c for c in SETTINGS if c not in ROWS and c != "forecast"]
    if (shown[held].nunique() > 1).any():
        raise SystemExit(f"the run varies {[c for c in held if shown[c].nunique() > 1]}, which a tornado does not show")
    base = shown.iloc[0]
    mean_cfs = inputs.loc[base["start"]: base["end"]].mean(numeric_only=True)

    def reads(setting, value):
        if setting == "forecast_components":
            value = mean_cfs[value.split("+")].sum() / mean_cfs["inflow"]
        return ROWS[setting][1].format(value)

    bars = []
    for case, settings in shown.iloc[1:].sort_values(list(ROWS)).iterrows():
        first, *rest = [c for c in ROWS if settings[c] != base[c]]
        label = ", ".join([reads(first, settings[first])] + [f"{ROWS[c][0].lower()} {reads(c, settings[c])}" for c in rest])
        bars.append({"case": case, "row": first, "label": label})
    return shown.index[0], pd.DataFrame(bars).set_index("case"), {c: f"{ROWS[c][0]} ({reads(c, base[c])})" for c in ROWS}


def draw_tornado(ax, loss, base, bars, order):
    """One tornado on ax: for each row of `order`, bottom to top, a bar from the base's loss to
    the lowest and the highest loss among the row's cases, each end labelled with its case. Cases
    that leave the loss where it was are named beside the base line, in ascending order; a tick
    marks any other case in between."""
    for y, setting in enumerate(order):
        row = bars[bars["row"] == setting]
        if row.empty:
            continue
        values = loss[row.index]
        low, high = min(values.min(), loss[base]), max(values.max(), loss[base])
        ax.barh(y, high - low, left=low, height=0.55, color=BLUE)
        named = {"left": values.idxmin() if values.min() < loss[base] - TORNADO_SAME else None,
                 "right": values.idxmax() if values.max() > loss[base] + TORNADO_SAME else None}
        text = {side: row.at[case, "label"] for side, case in named.items() if case is not None}
        between = [case for case in row.index if case not in named.values()]
        unchanged = [case for case in between if abs(values[case] - loss[base]) < TORNADO_SAME]
        free = [side for side in ("right", "left") if side not in text]
        if unchanged and free:
            text[free[0]] = ", ".join(row.at[case, "label"] for case in unchanged)
            between = [case for case in between if case not in unchanged]
        for case in between:
            ax.plot([values[case]] * 2, [y - 0.275, y + 0.275], color="white", lw=1)
        if "left" in text:
            ax.annotate(text["left"], (low, y), xytext=(-4, 0), textcoords="offset points", ha="right", va="center", color=DARK)
        if "right" in text:
            ax.annotate(text["right"], (high, y), xytext=(4, 0), textcoords="offset points", ha="left", va="center", color=DARK)
    ax.axvline(loss[base], color=DARK, lw=0.8)
    ax.grid(axis="x", alpha=0.2)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)


def plot_tornado(runs, inputs, path):
    """Persistence loss over the whole period for each case that changes its run's first case,
    one row per setting, in the order of ROWS; one panel per run, on one scale, titled with its
    pond and its base's loss (tornado_cases, draw_tornado)."""
    read = [tornado_cases(cases, inputs) for cases in runs]
    order = [c for c in reversed(ROWS) if any((bars["row"] == c).any() for _, bars, _ in read)]
    shown = pd.concat([cases.loc[[base, *bars.index], "loss_pct"] for cases, (base, bars, _) in zip(runs, read)])

    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(1, len(runs), figsize=(PAGE_WIDTH[0], 0.7 + 0.36 * len(order)), sharex=True, sharey=True,
                               layout="constrained", squeeze=False)
        for a, cases, (base, bars, _) in zip(ax[0], runs, read):
            draw_tornado(a, cases["loss_pct"], base, bars, order)
            usd_k = cases.at[base, "loss_usd"] / cases.at[base, "solves"] * 365.25 / 1e3
            a.set_title(f"Pond of {cases.at[base, 'storage_days']:.2g} days: {cases.at[base, 'loss_pct']:.2f}%, ${usd_k:.0f}k a year",
                        loc="left", fontsize=8)
        ax[0, 0].set_yticks(range(len(order)), [read[0][2][c] for c in order])
        room = 0.35 * (shown.max() - shown.min())  # for the labels at the bar ends
        ax[0, 0].set_xlim(shown.min() - room, shown.max() + room)
        fig.supxlabel("Persistence loss (% of perfect-foresight revenue)", fontsize=8)
        fig.savefig(path, dpi=300)
        plt.close(fig)


def table_release_months(cases, plants, inputs, hourly, path):
    """Where in the season a run's releases fall (a run made with --hourly): for each case with
    releases and each month, a year's release days, releases due and releases delivered in full,
    written as a table beside the figure and printed as releases due by month, a row per case.
    The figure: releases due a year by month, a bar for each way of setting release days under
    the first case's forecast and the base ψ rule, over the release days the month holds."""
    rows = []
    for case, settings in cases[cases["release_on"] != "none"].iterrows():
        hours, years = hourly.loc[case], settings["solves"] / 365.25
        can = release_schedule(plants[case], hours.index, settings["release_on"].split("+"), 1.0, 0, 1) > 0
        days = pd.DataFrame({"release_days": can.resample("D").max(), "due": (hours["release_flow"] > 0).resample("D").max(),
                             "short": (hours["release_short"] > 1).resample("D").max()})
        days["delivered"] = days["due"] & ~days["short"]
        by_month = days[["release_days", "due", "delivered"]].groupby(days.index.month).sum() / years
        for month, a_year in by_month[by_month["release_days"] > 0].iterrows():
            rows.append({**settings[SETTINGS], "design": release_design(settings), "month": month, **a_year})
    table = pd.DataFrame(rows)
    table.to_csv(path.with_suffix(".csv"), index=False)
    varied = [c for c in ("forecast", "design", "release_psi") if table[c].nunique() > 1]
    print(table.pivot_table(index=varied, columns="month", values="due", sort=False).round(1).to_string())
    print("release days a year:", table.groupby("month")["release_days"].max().round(1).to_dict())

    shown = table[(table["forecast"] == table["forecast"].iloc[0]) & table["release_psi"].isin([BASE["release_psi"], "none"])
                  | ((table["forecast"] == table["forecast"].iloc[0]) & (table["release_period_weeks"] == 1))]
    due = shown.drop_duplicates(["design", "month"]).pivot(index="month", columns="design", values="due")[list(dict.fromkeys(shown["design"]))]
    days = table.groupby("month")["release_days"].max()
    months = [m for m in due.index if days[m] >= 1]  # not a month with under one release day a year
    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(figsize=(PAGE_WIDTH[0] / 2, 2.8), layout="constrained")
        width = 0.8 / len(due.columns)
        ax.bar(range(len(months)), days[months], 0.86, color="none", edgecolor=GRID, lw=0.8, ls=":", label="Release days in the month")
        for i, (design, color) in enumerate(zip(due.columns, [GRID, AQUA, BLUE, RUST])):
            ax.bar([m + (i - (len(due.columns) - 1) / 2) * width for m in range(len(months))], due.loc[months, design], 0.9 * width,
                   color=color, label=design)
        ax.set_xticks(range(len(months)), [pd.Timestamp(2024, m, 1).strftime("%b") for m in months])
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel("Releases a year")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=7)
        fig.savefig(path, dpi=300)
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


def plot_releases(cases, plants, inputs, daily, path):
    """What releases cost a year, at the base's start hour. Left, under perfect foresight, against
    how many are owed: a calendar that adds days of the week, days chosen over the season, and
    the cheapest days with the whole season known (hindsight_frontier). Right, at the base's
    number owed: the calendar, one a week with the day chosen, and that many chosen over the
    season, a bar for each forecast, with its missed releases at MISSED_RELEASE_USD on top. The
    table of release_costs for every release case is written beside the figure, and the
    hindsight costs beside that."""
    alike, base, years = release_cases(cases)
    alike.drop(columns="case").to_csv(path.with_suffix(".csv"))
    plain = (alike[["release_cfs", "release_length_h"]] == base[["release_cfs", "release_length_h"]]).all(axis=1)
    usual = alike["release_psi"].isin([BASE["release_psi"], "none"]) & alike["release_notice_days"].isin([BASE["release_notice_days"], 0])
    shown = alike[plain & usual]
    season = shown[(shown["release_pick"] > 0) & (shown["release_period_weeks"] == 0)]
    among = season["release_on"].mode()[0] if len(season) else base["release_on"]
    adds_days = np.array([base["release_on"] in d.split("+") and set(d.split("+")) <= set(among.split("+")) for d in shown["release_on"]])
    designs = {"A calendar": shown[(shown["release_pick"] == 0) & adds_days],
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
    groups = {"A calendar": alike[(alike[RELEASE] == base[RELEASE]).all(axis=1)], "One a week,\nthe day chosen": weekly,
              "Chosen over\nthe season": as_many}
    forecasts = [f for f in LABELS if f in set(shown["forecast"])]

    with plt.rc_context({"font.size": 8}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(PAGE_WIDTH[0], 3.6), layout="constrained", sharey=True)
        for (design, of), style in zip(usual.items(), ["-", "--"]):
            line(left, of[of["forecast"] == "perfect"], design == "A calendar", color=BLUE, ls=style, label=design)
        if frontier is not None:
            left.plot(range(1, len(frontier) + 1), frontier / 1e3, color=DARK, lw=1, ls=":", label="Best possible, the season known")
        left.set_title("Against the number owed, under perfect foresight", loc="left", fontsize=8)
        left.set_xlabel("Releases owed a year")
        left.set_xlim(0)
        left.set_ylim(0)
        left.set_ylabel("Cost ($ thousand a year)")
        left.legend(frameon=False, loc="upper left", fontsize=7, handlelength=2.4, borderaxespad=0.2)

        width = 0.8 / len(forecasts)
        for i, forecast in enumerate(forecasts):
            of = [group[group["forecast"] == forecast] for group in groups.values()]
            at = [g + (i - (len(forecasts) - 1) / 2) * width for g, cases in enumerate(of) if len(cases)]
            paid = np.array([cases["release_cost_usd"].iloc[0] for cases in of if len(cases)]) / years / 1e3
            missed = np.array([MISSED_RELEASE_USD * cases["releases_missed"].iloc[0] for cases in of if len(cases)]) / years / 1e3
            right.bar(at, paid, 0.9 * width, color=COLORS[forecast], label=LABELS[forecast].split(" /")[0])
            right.bar(at, missed, 0.9 * width, bottom=paid, color=COLORS[forecast], alpha=0.4)
        right.set_xticks(range(len(groups)), list(groups))
        right.tick_params(axis="x", length=0)
        right.set_title(f"By forecast, {as_many['releases_owed'].iloc[0] / years:.0f} releases owed a year", loc="left", fontsize=8)
        handles, labels = right.get_legend_handles_labels()
        right.legend([*handles, Patch(color=DARK, alpha=0.4)], [*labels, f"Releases missed, at ${MISSED_RELEASE_USD:,} each"], frameon=False,
                     loc="upper right", fontsize=7, borderaxespad=0.2)
        for a in (left, right):
            a.grid(axis="y", alpha=0.25)
            a.spines[["top", "right"]].set_visible(False)
        left.grid(axis="x", alpha=0.25)
        fig.savefig(path, dpi=300)
        plt.close(fig)


def plot_release_psi(cases, plants, inputs, daily, path):
    """The two rules for ψ against the number of releases owed a year, for days chosen over the
    season at the base's flow, start, length and notice. Left: what the rule costs, its cost
    under perfect foresight above that of the cheapest days with the season known
    (hindsight_frontier). Right: what the result leans on the rule, the cost under persistence
    above that under perfect foresight, with a band of its standard error across the seasons
    the run holds from their start."""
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


def plot_release_tornado(cases, path):
    """The cost of one release delivered for each case that changes the base (release_cases) in
    one of RELEASE_ROWS, one row per setting (draw_tornado). Days chosen are one a week and the
    season's usual number in the run, among the days most often chosen from, at the base case's
    notice and ψ."""
    alike, base, _ = release_cases(cases)
    chosen = alike[(alike["release_pick"] > 0) & (alike["release_psi"] == BASE["release_psi"])
                   & (alike["release_notice_days"] == BASE["release_notice_days"]) & alike["release_period_weeks"].isin([0, 1])]
    among = chosen["release_on"].mode()[0] if len(chosen) else base["release_on"]
    chosen = chosen[chosen["release_pick"].isin([1, chosen.loc[chosen["release_period_weeks"] == 0, "release_pick"].mode().get(0, 1)])]
    bars = []
    for case, settings in alike.drop(index=base.name).iterrows():
        changed = [c for c in RELEASE_ROWS if settings[c] != base[c] and not (c == "release_on" and settings["release_pick"])]
        if len(changed) != 1 or (settings["release_pick"] and (case not in chosen.index or settings["release_on"] != among)):
            continue
        row = changed[0]
        label = (release_design(settings) if row in ("release_on", "release_pick")
                 else LABELS[settings[row]].split(" /")[0] if row == "forecast" else RELEASE_ROWS[row][1].format(settings[row]))
        bars.append({"case": case, "row": row, "label": label})
    bars = pd.DataFrame(bars).set_index("case")
    order = [c for c in reversed(RELEASE_ROWS) if (bars["row"] == c).any()]
    reads = {"release_on": release_design(base), "release_pick": "none", "forecast": LABELS[base["forecast"]].split(" /")[0].lower()}
    each = alike.loc[[base.name, *bars.index], "release_usd_each"]

    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(figsize=(PAGE_WIDTH[0], 0.7 + 0.36 * len(order)), layout="constrained")
        draw_tornado(ax, alike["release_usd_each"], base.name, bars, order)
        ax.set_yticks(range(len(order)), [f"{RELEASE_ROWS[c][0]} ({reads[c] if c in reads else RELEASE_ROWS[c][1].format(base[c])})" for c in order])
        room = 0.35 * (each.max() - each.min())  # for the labels at the bar ends
        ax.set_xlim(each.min() - room, each.max() + room)
        ax.set_xticks([tick for tick in ax.get_xticks() if 0 <= tick <= each.max() + room])
        ax.set_title(f"A release on the base calendar: ${base['release_usd_each']:,.0f}", loc="left", fontsize=8)
        ax.set_xlabel("Cost of a release delivered ($)")
        fig.savefig(path, dpi=300)
        plt.close(fig)


def plot_release_sweep(cases, plant, path):
    """Releases against pond size, for the cases with the first release case's flow, start and
    length and the base case's notice and ψ, and the ways of setting release days that are run at
    every pond size. Left: what owing releases adds to the persistence loss, a release missed
    beyond perfect foresight's counted at MISSED_RELEASE_USD. Right: the share of the releases
    owed that are delivered in full, by forecast. A line style for each way; a dashed line at the
    pond that holds one release."""
    table = release_costs(cases)
    first = table[table["release_on"] != "none"].iloc[0]
    same = ["release_cfs", "release_start_h", "release_length_h"]
    plain = table[same].isin([0]).all(axis=1) | ((table[same] == first[same]).all(axis=1) & table["release_psi"].isin([BASE["release_psi"], "none"])
                                                 & table["release_notice_days"].isin([BASE["release_notice_days"], 0]))
    table = table[plain].assign(design=lambda t: [("No releases" if c["release_on"] == "none" else release_design(c)) for _, c in t.iterrows()])
    table["delivered_pct"] = 100 * table["releases_delivered"] / table["releases_owed"]
    ponds = table.groupby("design")["storage_days"].nunique()
    designs = [d for d in dict.fromkeys(table["design"]) if ponds[d] == ponds.max() and d != "No releases"]
    years = first["solves"] / 365.25
    persistence = table[table["forecast"] == "persistence"].set_index(["design", "storage_days"])
    lost = (persistence["loss_usd"] + persistence["missed_usd"]).unstack("design")
    one_release = first["release_cfs"] * first["release_length_h"] / (24 * plant["model"]["mean_inflow_cfs"])

    with plt.rc_context({"font.size": 8}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(PAGE_WIDTH[0], 3.8), layout="constrained")
        for design, style in zip(designs, ["-", "--", ":"]):
            left.plot((lost[design] - lost["No releases"]).dropna() / years / 1e3, color=ORANGE, ls=style, lw=1.6, marker="o", ms=2, label=design)
        left.set_title(f"Added to the persistence loss by owing releases,\na missed release at ${MISSED_RELEASE_USD:,}", loc="left", fontsize=8)
        left.set_ylabel("$ thousand a year")
        for forecast in [f for f in LABELS if f in set(table["forecast"])]:
            for design, style in zip(designs, ["-", "--", ":"]):
                delivered = table[(table["forecast"] == forecast) & (table["design"] == design)].set_index("storage_days")["delivered_pct"].sort_index()
                right.plot(delivered, color=COLORS[forecast], ls=style, lw=1.6, marker="o", ms=2, label=f"{LABELS[forecast].split(' /')[0]}: {design}")
        right.set_title("Releases delivered in full\n(% of those owed)", loc="left", fontsize=8)
        right.set_ylim(0, 102)
        pond_axes((left, right), table["storage_days"].max(), plant["model"]["storage_days"])
        for a in (left, right):
            a.axvline(one_release, color=DARK, lw=0.8, ls="--")
        handles, labels = right.get_legend_handles_labels()
        fig.legend([*handles, Line2D([], [], color=DARK, lw=0.8, ls=":"), Line2D([], [], color=DARK, lw=0.8, ls="--")],
                   [*labels, "Current pond", "A pond that holds one release"], loc="outside lower center", ncols=3, frameon=False, fontsize=7)
        fig.savefig(path, dpi=300)
        plt.close(fig)


FIGURES = {"hourly": (plot_hourly, "hourly", ".png"), "daily": (plot_daily, "daily", ".png"),
           "months": (plot_months, "daily", ".png"),
           "years": (table_years, "daily", ".csv"), "segments": (table_segments, "daily", ".csv"),
           "storms": (table_storms, "daily", ".csv"), "around": (table_around, "daily", ".csv"),
           "sweep": (plot_sweep, "daily", ".png"), "tornado": (plot_tornado, "daily", ".png"),
           "window": (plot_window, "daily", ".png"), "bias": (plot_bias, "daily", ".png"),
           "releases": (plot_releases, "daily", ".png"), "release_tornado": (plot_release_tornado, "daily", ".png"),
           "release_sweep": (plot_release_sweep, "daily", ".png"), "release_psi": (plot_release_psi, "daily", ".png"),
           "release_months": (table_release_months, "hourly", ".png")}


if __name__ == "__main__":
    main()
