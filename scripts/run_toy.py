"""Toy example: rolling-window operation around storm events, perfect foresight vs. persistence.

Usage (from the repo root):
    python -m scripts.run_toy config/wilder.yaml [--storms 2023-10-08 2024-09-26 ...]

For each storm date, the simulated (and reported) period starts PRE_D days before the storm and
runs PERIOD_D days. Every case starts at the same pond level; revenue is adjusted for the change
in stored water, valued at μ. Cases: perfect, persistence and NWM (all with fixed releases), and
perfect without releases (to price the releases).

Writes:
    results/toy/<storm>/<case>_hourly.csv, <case>_solves.csv
    results/toy/cases.csv            one row per storm and case
    results/toy/summary.csv          one row per storm: loss vs perfect, release cost
    figures/toy_<storm>.png          price, natural inflow, outflow, pond level (sized for a page)
"""

import argparse

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd

from hydro.inputs import build_hourly
from hydro.plant import load_plant
from hydro.settings import FIGURES, RESULTS
from hydro.simulate import period_metrics, run_rolling

OUT = RESULTS / "toy"
# Storm dates = day the natural (forecast) inflow peaks; from results/data_check/toy_candidates.csv.
# 2025-10-31: the toy example (natural storm on low upstream flow; shows pre-storm drawdown);
# 2023-10-08: largest natural storm that stays below turbine capacity; 2024-09-26: smaller storm.
# Storms before 2023-09-20 (e.g. 2023-08-17) are excluded: NWM v3.0 starts then, and earlier
# forecasts come from a different model version.
STORMS = ["2025-10-31", "2023-10-08", "2024-09-26"]
CASES = {"perfect": ("perfect", True), "persistence": ("persistence", True), "nwm": ("nwm", True),
         "perfect_no_release": ("perfect", False)}
FORECASTS = ("perfect", "persistence", "nwm")  # cases plotted and compared to perfect foresight
PRE_D, PERIOD_D, WINDOW_D = 1, 7, 7
DATA_START, DATA_END = "2022-12-01", "2026-10-31"  # full record, so the natural scale k is fitted on it

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
DARK, GRID, SHADE = "#52514e", "#8a8984", "#e6e5e1"
COLORS = {"perfect": BLUE, "persistence": ORANGE, "nwm": AQUA}
LABELS = {"perfect": "Perfect", "persistence": "Persistence", "nwm": "NWM"}
FIGSIZE = (6.5, 5.0)  # inches: full text width; vertical space is the constraint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--storms", nargs="+", default=STORMS)
    args = ap.parse_args()
    plant = load_plant(args.config)
    df = build_hourly(plant, DATA_START, DATA_END)
    FIGURES.mkdir(exist_ok=True)

    rows = []
    for storm in args.storms:
        start = pd.Timestamp(storm) - pd.Timedelta(days=PRE_D)
        end = start + pd.Timedelta(days=PERIOD_D - 1)
        out_dir = OUT / storm
        out_dir.mkdir(parents=True, exist_ok=True)
        runs = {}
        for case, (method, releases) in CASES.items():
            hourly, log = run_rolling(plant, df, start, end, method, WINDOW_D, releases)
            hourly.to_csv(out_dir / f"{case}_hourly.csv")
            log.to_csv(out_dir / f"{case}_solves.csv", index=False)
            runs[case] = hourly
            rows.append(case_metrics(plant, df, storm, case, hourly, log))
        plot(plant, df, storm, runs)

    cases = pd.DataFrame(rows)
    cases.to_csv(OUT / "cases.csv", index=False)
    summary = summarize(cases)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:,.1f}"))


def case_metrics(plant, df, storm, case, hourly, log):
    """Storage-adjusted metrics for one simulated case (see hydro.simulate.period_metrics)."""
    return {"storm": storm, "case": case, **period_metrics(plant, df, hourly),
            "ramp_waived_days": int(log["ramp_waived"].sum()), "solve_ms": 1000 * log["solve_time"].mean()}


def summarize(cases):
    """One row per storm.

    loss_<forecast>   revenue loss relative to perfect foresight (% of perfect)
    release_cost_pct  revenue given up for the scheduled releases (% of revenue without releases)
    """
    rows = []
    for storm, g in cases.groupby("storm", sort=False):
        c = g.set_index("case")
        r = c["adj_revenue"]
        row = {"storm": storm, **{f: r[f] for f in FORECASTS}}
        for f in FORECASTS[1:]:
            row[f"loss_{f}_pct"] = 100 * (r["perfect"] - r[f]) / r["perfect"]
        row["release_cost_pct"] = 100 * (r["perfect_no_release"] - r["perfect"]) / r["perfect_no_release"]
        for f in FORECASTS[1:]:
            row[f"forced_h_{f}"] = c.at[f, "forced_h"]
        row.update({"ramp_waived_days": g["ramp_waived_days"].sum(), "spill_af": g["spill_af"].max(),
                    "solve_ms": g["solve_ms"].mean()})
        rows.append(row)
    return pd.DataFrame(rows)


def plot(plant, df, storm, runs):
    """Price, natural inflow, outflow and pond level over the simulated period, for each forecast.

    Sized to print at text width (FIGSIZE, inches) with one shared legend above the panels.
    Blue is perfect foresight throughout: in the inflow panel it is the actual inflow (= the perfect
    forecast) and the dashed lines are the forecasts each method made at midnight for that day's
    committed schedule. The inflow panel shows only the forecast (natural) part: known components
    such as upstream releases are identical in every case, so subtracting them isolates the
    forecast error.
    """
    t = runs["perfect"].index
    known = df.loc[t, [c["name"] for c in plant["inflow"]["components"] if not c["forecast"]]].sum(axis=1)
    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(4, 1, figsize=FIGSIZE, sharex=True, layout="constrained")

        for a in ax:  # shade release hours
            for h in t[runs["perfect"]["rec_flow"] > 0]:
                a.axvspan(h, h + pd.Timedelta(hours=1), color=SHADE, lw=0)

        ax[0].plot(t, runs["perfect"]["lmp_da"], color=DARK, lw=1, drawstyle="steps-post")
        ax[0].set_ylabel("Day-ahead\nprice ($/MWh)")

        ax[1].plot(t, runs["perfect"]["inflow"] - known, color=BLUE, lw=1.3, drawstyle="steps-post")
        for f in FORECASTS[1:]:
            ax[1].plot(t, runs[f]["inflow_fc"] - known, color=COLORS[f], lw=1.3, ls="--", drawstyle="steps-post")
        ax[1].set_ylabel("Natural\ninflow (cfs)")

        for f in FORECASTS:
            h = runs[f]
            ax[2].plot(t, h["q"] + h["s"], color=COLORS[f], lw=1, drawstyle="steps-post")
        ax[2].set_ylabel("Outflow\n(cfs)")

        lo, hi = plant["reservoir"]["band_ft"]
        for y in (lo, hi):
            ax[3].axhline(y, color=GRID, lw=0.8, ls=":")
        for f in FORECASTS:
            h = runs[f]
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

        handles = [Line2D([], [], color=COLORS[f], lw=1.3) for f in FORECASTS] + [
            Patch(color=SHADE), Line2D([], [], color=GRID, lw=0.8, ls=":"),
            Line2D([], [], color=GRID, marker="o", ms=3.5, ls="")]
        labels = ["Perfect / actual", "Persistence", "NWM", "Rec. release", "Pond band", "Forced deviation"]
        fig.legend(handles, labels, loc="outside upper center", ncol=6, frameon=False,
                   handlelength=1.4, handletextpad=0.5, columnspacing=1.0)
        fig.savefig(FIGURES / f"toy_{storm}.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
