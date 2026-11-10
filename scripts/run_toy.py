"""Toy example: rolling-window operation around storm events, perfect foresight vs. persistence.

Usage (from the repo root):
    python -m scripts.run_toy config/wilder.yaml [--storms 2023-10-08 2024-09-26 ...]

For each storm date, the simulated (and reported) period starts PRE_D days before the storm and
runs PERIOD_D days. Every case starts at the same pond level; revenue is adjusted for the change
in stored water, valued at μ. Cases: perfect and persistence (both with fixed releases), and
perfect without releases (to price the releases).

Writes:
    results/toy/<storm>/<case>_hourly.csv, <case>_solves.csv
    results/toy/cases.csv            one row per storm and case
    results/toy/summary.csv          one row per storm: loss vs perfect, release cost
    figures/toy_<storm>.png          price, inflow, outflow, pond level
"""

import argparse

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from hydro.inputs import build_hourly
from hydro.plant import load_plant
from hydro.settings import FIGURES, RESULTS
from hydro.simulate import run_rolling, water_value

OUT = RESULTS / "toy"
# Storm dates = day the natural (forecast) inflow peaks; from results/data_check/toy_candidates.csv.
# 2025-10-31: the toy example (natural storm on low upstream flow; shows pre-storm drawdown);
# 2023-10-08: largest natural storm that stays below turbine capacity;
# 2023-08-17: similar size, 14 h above capacity; 2024-09-26: smaller storm.
STORMS = ["2025-10-31", "2023-10-08", "2023-08-17", "2024-09-26"]
CASES = {"perfect": ("perfect", True), "persistence": ("persistence", True), "perfect_no_release": ("perfect", False)}
PRE_D, PERIOD_D, WINDOW_D = 1, 7, 7
DATA_START, DATA_END = "2022-12-01", "2026-10-31"  # full record, so the natural scale k is fitted on it

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
DARK, GRID = "#52514e", "#8a8984"
LEGEND = {"frameon": False, "loc": "upper left", "bbox_to_anchor": (1.01, 1), "fontsize": 9}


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
            rows.append(case_metrics(plant, df, storm, case, hourly, log, start))
        plot(plant, df, storm, runs)

    cases = pd.DataFrame(rows)
    cases.to_csv(OUT / "cases.csv", index=False)
    summary = summarize(cases)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:,.1f}"))


def case_metrics(plant, df, storm, case, hourly, log, start):
    """Metrics for one simulated case. adj_revenue = revenue + μ × (end storage − start storage)."""
    mu = water_value(plant, df, start)
    storage_value = mu * (hourly["v"].iloc[-1] - plant["model"]["v0"])
    return {
        "storm": storm, "case": case,
        "revenue": hourly["revenue"].sum(),
        "storage_change_value": storage_value,
        "adj_revenue": hourly["revenue"].sum() + storage_value,
        "spill_af": hourly["s"].sum() / 12.1,  # cfs·h -> acre-ft
        "forced_h": int(hourly["forced"].sum()),
        "rec_short_h": int((hourly["rec_short"] > 1).sum()),
        "solve_ms": 1000 * log["solve_time"].mean(),
    }


def summarize(cases):
    """One row per storm.

    loss_pct          revenue loss of persistence relative to perfect foresight (% of perfect)
    release_cost_pct  revenue given up for the scheduled releases (% of revenue without releases)
    """
    rows = []
    for storm, g in cases.groupby("storm", sort=False):
        r = g.set_index("case")["adj_revenue"]
        rows.append({
            "storm": storm,
            "perfect": r["perfect"], "persistence": r["persistence"],
            "loss_pct": 100 * (r["perfect"] - r["persistence"]) / r["perfect"],
            "release_cost_pct": 100 * (r["perfect_no_release"] - r["perfect"]) / r["perfect_no_release"],
            "forced_h_persistence": g.set_index("case").at["persistence", "forced_h"],
            "spill_af": g["spill_af"].max(),
            "solve_ms": g["solve_ms"].mean(),
        })
    return pd.DataFrame(rows)


def plot(plant, df, storm, runs):
    """Price, natural inflow, outflow and pond level over the simulated period: perfect vs persistence.

    The inflow panel shows only the forecast (natural) part: known components such as upstream
    releases are identical in every case, so subtracting them isolates the forecast error.
    """
    pf, ps = runs["perfect"], runs["persistence"]
    t = pf.index
    known = df.loc[t, [c["name"] for c in plant["inflow"]["components"] if not c["forecast"]]].sum(axis=1)
    fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True)

    for a in ax:  # shade release hours
        for h in t[pf["rec_flow"] > 0]:
            a.axvspan(h, h + pd.Timedelta(hours=1), color=AQUA, alpha=0.15, lw=0)
    release_patch = plt.Rectangle((0, 0), 1, 1, color=AQUA, alpha=0.15)

    ax[0].plot(t, pf["lmp_da"], color=DARK, lw=1.2, drawstyle="steps-post")
    ax[0].set(title="Day-ahead price", ylabel="$/MWh")
    ax[0].legend([release_patch], ["Scheduled release"], **LEGEND)

    ax[1].plot(t, pf["inflow"] - known, color=DARK, lw=1.4, drawstyle="steps-post", label="Actual\n(= perfect forecast)")
    ax[1].plot(t, ps["inflow_fc"] - known, color=ORANGE, lw=1.4, ls="--", drawstyle="steps-post",
               label="Persistence forecast")
    ax[1].set(title="Natural inflow", ylabel="cfs")
    ax[1].legend(**LEGEND)

    ax[2].plot(t, pf["q"] + pf["s"], color=BLUE, lw=1.2, drawstyle="steps-post", label="Perfect")
    ax[2].plot(t, ps["q"] + ps["s"], color=ORANGE, lw=1.2, drawstyle="steps-post", label="Persistence")
    ax[2].axhline(plant["model"]["q_max"], color=GRID, lw=0.8, ls=":", label="Turbine capacity")
    ax[2].set(title="Outflow (turbines + spill)", ylabel="cfs")
    ax[2].legend(**LEGEND)

    lo, hi = plant["reservoir"]["band_ft"]
    ax[3].plot(t, pf["elev_ft"], color=BLUE, lw=1.5, label="Perfect")
    ax[3].plot(t, ps["elev_ft"], color=ORANGE, lw=1.5, label="Persistence")
    f = ps["forced"]
    ax[3].scatter(t[f], ps["elev_ft"][f], color=ORANGE, s=14, zorder=3, label="Forced deviation\n(persistence)")
    for i, y in enumerate((lo, hi)):
        ax[3].axhline(y, color=GRID, lw=0.8, ls=":", label="Operating band" if i == 0 else None)
    ax[3].set(title="Pond level", ylabel="ft")
    ax[3].legend(**LEGEND)

    ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    for a in ax:
        a.grid(alpha=0.2)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / f"toy_{storm}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
