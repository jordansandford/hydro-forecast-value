"""Draw a figure or build a table from a run in results/.

    hourly    price, natural inflow, outflow and pond level by hour, one line per forecast (a run
              made with --hourly)
    daily     natural inflow and the perfect − persistence revenue gap by day
    years     loss against perfect foresight by water year, with the part on storm days (a table)
    segments  loss against perfect foresight for every case of the run, over the whole period and
              split by water year, kind of day and season (a table)
    sweep     loss against pond size: over all days, for each period, and the all-days loss
              stacked by period; with the segments table it is drawn from
    tornado   loss for each case of the run that changes its first case, one row per setting changed
    tornado_by_period  the same rows with the loss split into storm windows by season and other days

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
# The settings a tornado shows, top to bottom, each with its row title and how a value of it reads.
ROWS = {"forecast_components": ("Inflow that is forecast", "{:.0%}"), "lead_h": ("Schedule fixed ahead", "{} h"),
        "known_days": ("Dam releases known", "{} d"), "forecast_days": ("Forecast covers", "{} d"),
        "price_days": ("Prices known", "{} d"), "settlement": ("Settlement", "{}"),
        "window_days": ("Planning window", "{} d"), "mu_scale": ("Water value μ", "× {:g}")}
TORNADO_SAME = 0.01  # points of loss within which a case counts as leaving the loss where it was
PAGE_WIDTH = (6.5, 5.0)  # inches: full text width of the report; vertical space is the constraint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("figure", choices=FIGURES)
    ap.add_argument("--name", nargs="+", default=["scratch"], help="the run to draw from; a tornado takes several, a panel each")
    args = ap.parse_args()

    draw, rows_per, ending = FIGURES[args.figure]
    name = args.name[0]
    cases = read_cases(RESULTS / f"{name}.csv")
    time = {"hourly": "t", "daily": "day"}[rows_per]
    rows = pd.read_csv(RESULTS / f"{name}_{rows_per}.csv", index_col=["case", time], parse_dates=[time])

    inflow_cfs = mean_inflow(load_plant(args.config))
    own = load_plant(args.config, mean_inflow_cfs=inflow_cfs)
    plants = {case: load_plant(args.config, days, inflow_cfs) for case, days in cases["storage_days"].items()}
    inputs = inputs_for_run(own, cases["start"].min(), cases["end"].max(), cases["window_days"].max(), cases["lead_h"].max())
    path = RESULTS / f"{name}_{args.figure}{ending}"

    if args.figure in ("segments", "tornado_by_period"):
        draw(cases, plants, inputs, rows, path)
    elif args.figure == "tornado":
        draw([read_cases(RESULTS / f"{n}.csv") for n in args.name], inputs, path)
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
    """Persistence loss against pond size, for the cases that share the first one's other settings;
    the run's other settings are left to its tables.
    Left: all days, as a share of perfect-foresight revenue (the period scored as one), with the
    range across water years (each scored at its own μ).
    Middle: each period, as a share of that period's own revenue.
    Right: the all-days loss again, stacked by the period it falls in.
    The dotted line is the plant's own pond, of own_days days.
    """
    table = segment_losses(cases, plants, inputs, daily)
    table.to_csv(path.with_name(path.stem.removesuffix("sweep") + "segments.csv"), index=False)
    fixed = [c for c in SETTINGS if c != "storage_days"]
    first = table.iloc[0][fixed]
    rows = table[(table[fixed] == first).all(axis=1)]
    whole = cases[(cases[fixed] == first).all(axis=1)].set_index("storage_days")["loss_pct"].sort_index()
    years = rows[rows["split"] == "water_year"].pivot(index="storage_days", columns="segment", values="loss_pct")
    by_period = rows[rows["split"] == "period"]
    own = by_period.pivot(index="storage_days", columns="segment", values="loss_pct")
    usd = by_period.pivot(index="storage_days", columns="segment", values="loss_usd")
    part = usd.div(usd.sum(axis=1), axis=0).mul(whole, axis=0)  # each period's part of the all-days loss

    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(1, 3, figsize=(PAGE_WIDTH[0], 3.1), layout="constrained")
        ax[0].fill_between(years.index, years.min(axis=1), years.max(axis=1), color=ORANGE, alpha=0.15, lw=0,
                           label="Range across water years")
        ax[0].plot(whole, color=ORANGE, lw=2, marker="o", ms=2.5, label="All water years")
        ax[0].set_title("All days\n(% of perfect-foresight revenue)", loc="left", fontsize=8)
        ax[0].set_ylabel("Persistence loss (%)")

        below = pd.Series(0.0, index=part.index)
        for period, (label, color) in PERIODS.items():
            ax[1].plot(own[period], color=color, lw=1.6, marker="o", ms=2, label=label)
            ax[2].fill_between(part.index, below, below + part[period], color=color, alpha=0.6, lw=0)
            below = below + part[period]
        ax[1].set_title("Each period\n(% of that period's revenue)", loc="left", fontsize=8)
        ax[2].set_title("All days, split by period\n(% of revenue, as on the left)", loc="left", fontsize=8)
        ax[2].set_ylim(ax[0].get_ylim())  # the same measure as the left panel
        ax[2].tick_params(labelleft=False)
        handles, labels = zip(*(a.get_legend_handles_labels() for a in ax))
        fig.legend([*sum(handles, []), Line2D([], [], color=DARK, lw=0.8, ls=":")], [*sum(labels, []), "Current pond"],
                   loc="outside lower center", ncols=3, frameon=False)

        ticks = [t for t in (0, 0.1, 1, 10, 100) if t <= whole.index.max()]
        for a in ax:
            a.set_xscale("symlog", linthresh=0.01, linscale=0.4)  # even steps per factor of ten, with room for zero
            a.set_xticks(ticks, [f"{t:g}" for t in ticks])
            a.set_xlim(0, whole.index.max())
            a.minorticks_off()
            a.set_xlabel("Storage (days of mean inflow)")
            a.axvline(own_days, color=DARK, lw=0.8, ls=":")
            a.axhline(0, color=DARK, lw=0.6)
            a.grid(alpha=0.2)
            a.spines[["top", "right"]].set_visible(False)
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


def draw_tornado(ax, loss, base, bars, order, name_unchanged=True):
    """One tornado on ax: for each row of `order`, bottom to top, a bar from the base's loss to
    the lowest and the highest loss among the row's cases, each end labelled with its case. Cases
    that leave the loss where it was are named beside the base line, in ascending order, or go
    unnamed; a tick marks any other case in between."""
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
        if name_unchanged and unchanged and free:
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


def plot_tornado_by_period(cases, plants, inputs, daily, path):
    """The tornado's rows, in its order, with the loss split by period: each panel is the part of
    the loss that falls in one period, as a share of all perfect-foresight revenue, so the panels
    add up to the tornado and share its scale."""
    base, bars, titles = tornado_cases(cases, inputs)
    order = [c for c in reversed(ROWS) if (bars["row"] == c).any()]
    table = segment_losses(cases.loc[[base, *bars.index, *cases.index[cases["forecast"] == "perfect"]]], plants, inputs, daily)
    table = table[table["split"] == "period"].merge(cases.reset_index()[["case", *SETTINGS]], on=SETTINGS)
    part = table.pivot(index="case", columns="segment", values="loss_usd")
    part = 100 * part.div(table.groupby("case")["perfect_usd"].sum(), axis=0)

    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(1, len(PERIODS), figsize=(PAGE_WIDTH[0], 0.7 + 0.36 * len(order)), sharex=True, sharey=True,
                               layout="constrained")
        for a, (period, (label, _)) in zip(ax, PERIODS.items()):
            draw_tornado(a, part[period], base, bars, order, name_unchanged=False)
            a.set_title(label.replace("Storm windows", "Storms"), loc="left", fontsize=8)
        ax[0].set_yticks(range(len(order)), [titles[c] for c in order])
        room = 0.3 * (part.max().max() - part.min().min())  # for the labels at the bar ends
        ax[0].set_xlim(part.min().min() - room, part.max().max() + room)
        fig.supxlabel("Persistence loss in the period (% of all perfect-foresight revenue)", fontsize=8)
        fig.savefig(path, dpi=300)
        plt.close(fig)


FIGURES = {"hourly": (plot_hourly, "hourly", ".png"), "daily": (plot_daily, "daily", ".png"),
           "years": (table_years, "daily", ".csv"), "segments": (table_segments, "daily", ".csv"),
           "sweep": (plot_sweep, "daily", ".png"), "tornado": (plot_tornado, "daily", ".png"),
           "tornado_by_period": (plot_tornado_by_period, "daily", ".png")}


if __name__ == "__main__":
    main()
