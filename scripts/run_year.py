"""Full-year rolling-horizon operation: perfect foresight vs persistence (exploratory).

Usage (from the repo root):
    python -m scripts.run_year config/wilder.yaml [--year 2024]

No recreational releases: the config has no release season yet, and a release every
Saturday all year would be unrealistic.

Writes:
    results/year/<year>/<case>_hourly.csv, <case>_solves.csv
    results/year/<year>/daily.csv     storage-adjusted revenue per day and the perfect − persistence gap
    results/year/<year>/summary.csv
    figures/year_<year>.png           daily natural inflow and daily gap
"""

import argparse
import time

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from hydro.inputs import build_hourly
from hydro.plant import load_plant
from hydro.settings import FIGURES, RESULTS
from hydro.simulate import daily_adjusted_revenue, period_metrics, run_rolling
from scripts.run_toy import BLUE, DARK, DATA_END, DATA_START, WINDOW_D

CASES = ("perfect", "persistence")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--year", type=int, default=2024)
    args = ap.parse_args()
    plant = load_plant(args.config)
    df = build_hourly(plant, DATA_START, DATA_END)
    start, end = pd.Timestamp(f"{args.year}-01-01"), pd.Timestamp(f"{args.year}-12-31")
    out = RESULTS / "year" / str(args.year)
    out.mkdir(parents=True, exist_ok=True)

    runs, logs, met, wall = {}, {}, {}, {}
    for case in CASES:
        t0 = time.time()
        runs[case], logs[case] = run_rolling(plant, df, start, end, case, WINDOW_D, releases=False)
        wall[case] = time.time() - t0
        runs[case].to_csv(out / f"{case}_hourly.csv")
        logs[case].to_csv(out / f"{case}_solves.csv", index=False)
        met[case] = period_metrics(plant, df, runs[case])

    daily = pd.DataFrame({c: daily_adjusted_revenue(plant, df, runs[c]) for c in CASES})
    daily["gap"] = daily["perfect"] - daily["persistence"]
    daily["natural_mean_cfs"] = df.loc[runs["perfect"].index, "natural"].resample("D").mean()
    daily.to_csv(out / "daily.csv", index_label="day")

    p, s = met["perfect"]["adj_revenue"], met["persistence"]["adj_revenue"]
    gap = daily["gap"].sort_values(ascending=False)
    summary = pd.DataFrame([{
        "year": args.year, "perfect": p, "persistence": s, "gap_usd": p - s, "loss_pct": 100 * (p - s) / p,
        "top10_days_share_of_gap": gap.head(10).sum() / gap.sum(),
        "days_persistence_better": int((daily["gap"] < 0).sum()),
        "forced_h_persistence": met["persistence"]["forced_h"],
        "ramp_waived_days_perfect": int(logs["perfect"]["ramp_waived"].sum()),
        "ramp_waived_days_persistence": int(logs["persistence"]["ramp_waived"].sum()),
        "spill_af_perfect": met["perfect"]["spill_af"], "spill_af_persistence": met["persistence"]["spill_af"],
        "solves": len(logs["perfect"]), "solve_ms_mean": 1000 * logs["perfect"]["solve_time"].mean(),
        "build_ms_mean": 1000 * logs["perfect"]["build_time"].mean(), "wall_s_per_case": sum(wall.values()) / len(wall),
    }])
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.T.to_string(header=False, float_format=lambda x: f"{x:,.3f}"))
    print("\n\tgap by month ($):", daily["gap"].resample("MS").sum().round(0).set_axis(range(1, 13)).to_dict())
    print("\ttop 10 days by gap:", {str(d.date()): round(v) for d, v in gap.head(10).items()})
    print("\tramp waived on:", {c: [str(d) for d in logs[c].loc[logs[c]["ramp_waived"], "day"]] for c in CASES})

    plot(daily, args.year)


def plot(daily, year):
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    ax[0].plot(daily.index, daily["natural_mean_cfs"], color=DARK, lw=1.2)
    ax[0].set(title="Natural inflow (daily mean)", ylabel="cfs")
    ax[1].bar(daily.index, daily["gap"], width=1.0, color=BLUE)
    ax[1].axhline(0, color=DARK, lw=0.8)
    ax[1].set(title="Daily revenue gap, perfect foresight − persistence (storage-adjusted)", ylabel="$")
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    for a in ax:
        a.grid(alpha=0.2)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / f"year_{year}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
