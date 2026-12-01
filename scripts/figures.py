"""Draw a figure or build a table from a run in results/ (<name>.csv and <name>_hourly.csv).

    hourly   price, natural inflow, outflow and pond level by hour, one line per forecast
    daily    natural inflow and the perfect − persistence revenue gap by day
    years    loss against perfect foresight by water year, with the part on storm days (a table)

Only the cases that share the first case's settings (other than the forecast) are used.
"""

import argparse

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from hydro.inputs import forecast_columns, storm_days, water_year
from hydro.plant import load_plant
from hydro.settings import RESULTS
from hydro.simulate import SETTINGS, daily_adjusted_revenue, inputs_for_run, period_metrics

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
DARK, GRID, SHADE = "#52514e", "#8a8984", "#e6e5e1"
COLORS = {"perfect": BLUE, "persistence": ORANGE, "nwm": AQUA}
LABELS = {"perfect": "Perfect / actual", "persistence": "Persistence", "nwm": "NWM"}
PAGE_WIDTH = (6.5, 5.0)  # inches: full text width of the report; vertical space is the constraint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("figure", choices=FIGURES)
    ap.add_argument("--name", default="scratch", help="the run to draw from")
    args = ap.parse_args()

    table = pd.read_csv(RESULTS / f"{args.name}.csv", index_col="case")
    hourly = pd.read_csv(RESULTS / f"{args.name}_hourly.csv", index_col=["case", "t"], parse_dates=["t"])
    others = [c for c in SETTINGS if c != "forecast"]
    shown = table.index[(table[others] == table[others].iloc[0]).all(axis=1)]
    runs = {table.at[case, "forecast"]: hourly.loc[case] for case in shown}
    if "perfect" not in runs:
        raise SystemExit("the run has no perfect-foresight case to compare against")

    plant = load_plant(args.config, table["storage_scale"].iloc[0])
    inputs = inputs_for_run(plant, table["start"].iloc[0], table["end"].iloc[0], table["window_days"].max(),
                            table["lead_h"].max())
    draw, suffix = FIGURES[args.figure]
    path = RESULTS / f"{args.name}_{args.figure}{suffix}"
    draw(plant, inputs, runs, path)
    print(f"\twrote {path.relative_to(RESULTS.parent)}")


def plot_hourly(plant, inputs, runs, path):
    """Blue is perfect foresight throughout: in the inflow panel it is the actual inflow, and the
    dashed lines are the forecasts each method made at midnight for that day's committed schedule.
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
    natural = inputs.loc[perfect.index, forecast_columns(plant)].sum(axis=1).resample("D").mean()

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
    """One row per water year and forecast, and their sum.

    Each year stands alone: its change in stored water is valued at its own end-of-year μ, as a run
    of that year would be scored.
    """
    storm = storm_days(plant, inputs)
    rows = []
    for year, index in runs["perfect"].groupby(water_year(runs["perfect"].index)).groups.items():
        totals, daily = {}, {}
        for f, h in runs.items():
            v_before = h["v"].shift(1, fill_value=plant["model"]["v_start"]).loc[index[0]]
            totals[f] = period_metrics(plant, inputs, h.loc[index], v_before)
            daily[f] = daily_adjusted_revenue(plant, inputs, h.loc[index], v_before)
        on_storm_days = storm.reindex(daily["perfect"].index)
        for f in runs:
            if f == "perfect":
                continue
            loss = daily["perfect"] - daily[f]
            rows.append({
                "water_year": str(year), "forecast": f,
                "perfect_usd": totals["perfect"]["adj_revenue"],
                "loss_usd": loss.sum(),
                "extra_spill_af": totals[f]["spill_af"] - totals["perfect"]["spill_af"],
                "forced_h": totals[f]["forced_h"],
                "days": len(loss), "storm_days": int(on_storm_days.sum()),
                "storm_loss_usd": loss[on_storm_days].sum(),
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


FIGURES = {"hourly": (plot_hourly, ".png"), "daily": (plot_daily, ".png"), "years": (table_years, ".csv")}


if __name__ == "__main__":
    main()
