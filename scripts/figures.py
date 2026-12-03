"""Draw a figure or build a table from a run in results/.

    hourly    price, natural inflow, outflow and pond level by hour, one line per forecast (a run
              made with --hourly)
    daily     natural inflow and the perfect − persistence revenue gap by day
    years     loss against perfect foresight by water year, with the part on storm days (a table)
    segments  loss against perfect foresight for every case of the run, over the whole period and
              split by water year, kind of day and season (a table)
    sweep     loss against pond size, over all days and by period, with the segments table it is
              drawn from

hourly, daily and years use only the cases that share the first case's settings (other than the
forecast).
"""

import argparse

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from hydro.inputs import forecast_columns, mean_inflow, storm_days, water_year
from hydro.plant import load_plant
from hydro.results import SETTINGS, daily_adjusted_revenue, loss_by_day, read_cases, segment_losses
from hydro.settings import RESULTS
from hydro.simulate import WHOLE_PERIOD, inputs_for_run

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
DARK, GRID, SHADE = "#52514e", "#8a8984", "#e6e5e1"
COLORS = {"perfect": BLUE, "persistence": ORANGE, "nwm": AQUA}
LABELS = {"perfect": "Perfect / actual", "persistence": "Persistence", "nwm": "NWM"}
PERIODS = {"other days": ("Other days", GRID), "storms Jun-Feb": ("Storm windows, June–February", "#a8421a"),
           "storms Mar-May": ("Storm windows, March–May", BLUE)}
VARIANTS = {"known_days": "dam releases known {} days", "price_days": "prices known {} days",
            "lead_h": "schedules fixed {} h ahead"}
PAGE_WIDTH = (6.5, 5.0)  # inches: full text width of the report; vertical space is the constraint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("figure", choices=FIGURES)
    ap.add_argument("--name", default="scratch", help="the run to draw from")
    args = ap.parse_args()

    draw, rows_per, ending = FIGURES[args.figure]
    cases = read_cases(RESULTS / f"{args.name}.csv")
    time = {"hourly": "t", "daily": "day"}[rows_per]
    rows = pd.read_csv(RESULTS / f"{args.name}_{rows_per}.csv", index_col=["case", time], parse_dates=[time])

    inflow_cfs = mean_inflow(load_plant(args.config))
    own = load_plant(args.config, mean_inflow_cfs=inflow_cfs)
    plants = {case: load_plant(args.config, days, inflow_cfs) for case, days in cases["storage_days"].items()}
    inputs = inputs_for_run(own, cases["start"].min(), cases["end"].max(), cases["window_days"].max(), cases["lead_h"].max())
    path = RESULTS / f"{args.name}_{args.figure}{ending}"

    if args.figure == "segments":
        draw(cases, plants, inputs, rows, path)
    elif args.figure == "sweep":
        draw(cases, plants, inputs, rows, path, own["model"]["storage_days"])
    else:
        others = [c for c in SETTINGS if c != "forecast"]
        shown = cases.index[(cases[others] == cases[others].iloc[0]).all(axis=1) & (cases["forecast"] != WHOLE_PERIOD)]
        runs = {cases.at[case, "forecast"]: rows.loc[case] for case in shown}
        if "perfect" not in runs:
            raise SystemExit("the run has no perfect-foresight case to compare against")
        draw(plants[shown[0]], inputs, runs, path)
    print(f"\twrote {path.relative_to(RESULTS.parent)}")


def plot_hourly(plant, inputs, runs, path):
    """Blue is perfect foresight throughout: in the inflow panel it is the actual inflow, and the
    dashed lines are the forecasts each method made when that day's schedule was fixed.
    The inflow panel shows only the forecast (natural) part: known components such as upstream
    releases are identical in every case, so subtracting them isolates the forecast error.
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

        handles = [Line2D([], [], color=COLORS[f], lw=1.3) for f in runs] + [
            Patch(color=SHADE), Line2D([], [], color=GRID, lw=0.8, ls=":"),
            Line2D([], [], color=GRID, marker="o", ms=3.5, ls="")]
        labels = [LABELS[f] for f in runs] + ["Rec. release", "Pond band", "Forced deviation"]
        fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False,
                   handlelength=1.4, handletextpad=0.5, columnspacing=1.0)
        fig.savefig(path, dpi=300)
        plt.close(fig)


def plot_daily(plant, inputs, runs, path):
    perfect = runs["perfect"]
    gap = daily_adjusted_revenue(plant, inputs, perfect) - daily_adjusted_revenue(plant, inputs, runs["persistence"])
    natural = inputs[forecast_columns(plant)].sum(axis=1).resample("D").mean().reindex(perfect.index)

    fig, ax = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    ax[0].plot(natural.index, natural, color=DARK, lw=1.2)
    ax[0].set(title="Natural inflow (daily mean)", ylabel="cfs")
    ax[1].bar(gap.index, gap, width=1.0, color=BLUE)
    ax[1].axhline(0, color=DARK, lw=0.8)
    ax[1].set(title="Daily revenue gap, perfect foresight − persistence (storage-adjusted)", ylabel="$")
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    for a in ax:
        a.grid(alpha=0.2)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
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


def plot_sweep(cases, plants, inputs, daily, path, own_days):
    """Persistence loss against pond size, for the cases that share the first one's other settings.
    Left: all days, as a share of perfect-foresight revenue, with the range across water years.
    Right: each period, as a share of that period's revenue; every other set of settings in the run
    adds its June–February storm line, dashed. The dotted line is the plant's own pond, of own_days
    days.
    """
    table = segment_losses(cases, plants, inputs, daily)
    table.to_csv(path.with_name(path.stem.removesuffix("sweep") + "segments.csv"), index=False)
    fixed = [c for c in SETTINGS if c != "storage_days"]
    sweeps = {key: part.pivot(index="storage_days", columns=["split", "segment"], values="loss_pct")
              for key, part in table.groupby(fixed, sort=False)}
    (first, loss), *others = sweeps.items()
    years, storm = loss["water_year"], "storms Jun-Feb"

    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(1, 2, figsize=(PAGE_WIDTH[0], 3.4), layout="constrained")
        ax[0].fill_between(years.index, years.min(axis=1), years.max(axis=1), color=ORANGE, alpha=0.15, lw=0,
                           label="Range across water years")
        ax[0].plot(loss["all"], color=ORANGE, lw=2, marker="o", ms=3, label="All water years")
        ax[0].set_title("All days (% of perfect-foresight revenue)", loc="left", fontsize=8)
        ax[0].set_ylabel("Persistence loss (%)")

        for period, (label, color) in PERIODS.items():
            ax[1].plot(loss["period"][period], color=color, lw=1.8, marker="o", ms=2.5, label=label)
        for key, other in others:
            differs = [VARIANTS.get(c, c + " {}").format(value) for c, value, shown in zip(fixed, key, first) if value != shown]
            ax[1].plot(other["period"][storm].dropna(), color=PERIODS[storm][1], lw=1.1, ls="--", marker="o", ms=2,
                       label=f"{PERIODS[storm][0]}: {', '.join(differs)}")
        ax[1].set_title("By period (% of that period's revenue)", loc="left", fontsize=8)
        handles, labels = zip(*(a.get_legend_handles_labels() for a in ax))
        fig.legend(sum(handles, []), sum(labels, []), loc="outside lower center", ncols=2, frameon=False)

        ticks = [t for t in (0, 0.01, 0.1, 1, 10, 100) if t <= years.index.max()]
        for a in ax:
            a.set_xscale("symlog", linthresh=0.01, linscale=0.4)  # even steps per factor of ten, with room for zero
            a.set_xticks(ticks, [f"{t:g}" for t in ticks])
            a.set_xlim(0, years.index.max())
            a.minorticks_off()
            a.set_xlabel("Usable storage (days of mean inflow)")
            a.axvline(own_days, color=DARK, lw=0.8, ls=":")
            a.axhline(0, color=DARK, lw=0.6)
            a.grid(alpha=0.2)
            a.spines[["top", "right"]].set_visible(False)
        ax[0].annotate("Current pond", (own_days, ax[0].get_ylim()[1]), xytext=(3, -2), textcoords="offset points",
                       va="top", color=DARK)
        fig.savefig(path, dpi=300)
        plt.close(fig)


FIGURES = {"hourly": (plot_hourly, "hourly", ".png"), "daily": (plot_daily, "daily", ".png"),
           "years": (table_years, "daily", ".csv"), "segments": (table_segments, "daily", ".csv"),
           "sweep": (plot_sweep, "daily", ".png")}


if __name__ == "__main__":
    main()
