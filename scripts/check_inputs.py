"""Build the hourly input table and run the data gate (PLAN.md §3).

Usage (from the repo root):
    python -m scripts.check_inputs config/wilder.yaml

Writes:
    data/processed/<plant>_hourly.csv       model inputs
    results/data_check/daily_balance.csv     daily water-balance residuals
    results/data_check/lag_scan.csv          upstream-gauge lag correlation
    results/data_check/toy_candidates.csv    candidate toy periods (moderate storms)
    figures/data_check.png                   inflow vs outflow, residuals, monthly bias
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from hydro.config import load_plant
from hydro.inputs import RAW, build_hourly, check_balance, lag_scan, load_gauge, save_hourly

OUT = Path("results/data_check")
FIG = Path("figures")
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"

# Toy-period screen: summer/fall, moderate storm (see PLAN.md §1)
SEASON = range(6, 11)                 # Jun-Oct
PEAK_RANGE = (8000, 11700)            # peak total inflow in the period (cfs)
PERIOD_D, WARMUP_D, WINDOW_D = 7, 3, 7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    plant = load_plant(ap.parse_args().config)
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)

    df = build_hourly(plant)
    print(f"\twrote {save_hourly(df, plant)}")
    summarize(df, plant)

    reg = plant["inflow"]["regulated"]
    scan = lag_scan(load_gauge(RAW, reg["site"])["cfs"], df["outflow_obs"])
    scan.to_csv(OUT / "lag_scan.csv", index_label="lag_h")
    print(f"\tlag scan: best lag {scan.idxmax()} h (corr {scan.max():.2f}); "
          f"configured {reg['lag_h']} h (corr {scan[reg['lag_h']]:.2f})")

    daily = check_balance(df, plant)
    daily.to_csv(OUT / "daily_balance.csv")
    report_balance(daily, plant)

    cands = toy_candidates(df)
    cands.to_csv(OUT / "toy_candidates.csv", index=False)
    print("\ttoy candidates (top 8):")
    print(cands.head(8).to_string(index=False, float_format=lambda x: f"{x:,.1f}"))

    plot(daily, plant)
    print(f"\twrote {FIG / 'data_check.png'}")


def summarize(df, plant):
    print(f"\tperiod {df.index.min()} -> {df.index.max()} ({len(df):,} h)")
    print("\tmissing (% of hours): " + ", ".join(f"{c} {df[c].isna().mean():.1%}"
                                             for c in ["lmp_da", "regulated", "proxy", "outflow_obs"]))
    print(f"\tapproved hours: {df['approved'].mean():.1%}")
    k = df.attrs["k"]
    ok = df["inflow"].notna()
    share = df.loc[ok, "natural"].mean() / df.loc[ok, "inflow"].mean()
    summer = ok & df.index.month.isin(SEASON)
    share_s = df.loc[summer, "natural"].mean() / df.loc[summer, "inflow"].mean()
    print(f"\tk = {k:.3f}; natural share of inflow: all {share:.1%}, Jun-Oct {share_s:.1%}")


def report_balance(daily, plant):
    r = daily["resid"]
    cap = plant["model"]["v_max"] / 24
    print(f"\tdaily residual (inflow - outflow, cfs): mean {r.mean():,.0f}, sd {r.std():,.0f}, "
          f"|r| p50 {r.abs().median():,.0f}, p90 {r.abs().quantile(0.9):,.0f}; band = {cap:,.0f} cfs·day")
    print(f"\tdays within band: {daily['within_band'].mean():.1%} of {len(daily):,} complete days")
    m = r.groupby(r.index.month).mean()
    print("\tmonthly mean residual (cfs): " + ", ".join(f"{i}:{v:,.0f}" for i, v in m.items()))


def toy_candidates(df):
    """Rank 7-day periods with a moderate natural-flow surge and clean data.

    Each candidate needs approved, complete data for warm-up + period + look-ahead window.
    surge = max natural flow in the period / median natural flow in the warm-up days.
    """
    rows = []
    for start in pd.date_range(df.index.min().normalize() + pd.Timedelta(days=WARMUP_D),
                               df.index.max().normalize() - pd.Timedelta(days=PERIOD_D + WINDOW_D), freq="D"):
        if start.month not in SEASON:
            continue
        span = df.loc[start - pd.Timedelta(days=WARMUP_D): start + pd.Timedelta(days=PERIOD_D + WINDOW_D, hours=-1)]
        if span[["lmp_da", "inflow", "outflow_obs"]].isna().any().any() or not span["approved"].all():
            continue
        per = df.loc[start: start + pd.Timedelta(days=PERIOD_D, hours=-1)]
        warm = df.loc[start - pd.Timedelta(days=WARMUP_D): start - pd.Timedelta(hours=1)]
        peak = per["inflow"].max()
        if not PEAK_RANGE[0] <= peak <= PEAK_RANGE[1]:
            continue
        rows.append({"start": start.date(), "peak_inflow": peak, "peak_natural": per["natural"].max(),
                     "surge": per["natural"].max() / warm["natural"].median(),
                     "lmp_mean": per["lmp_da"].mean(), "lmp_max": per["lmp_da"].max()})
    c = pd.DataFrame(rows).sort_values("surge", ascending=False)
    keep, taken = [], []  # drop candidates overlapping a better one
    for _, row in c.iterrows():
        s = pd.Timestamp(row["start"])
        if all(abs((s - t).days) >= PERIOD_D for t in taken):
            keep.append(row)
            taken.append(s)
    return pd.DataFrame(keep)


def plot(daily, plant):
    cap = plant["model"]["v_max"] / 24
    fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=False)

    ax[0].plot(daily.index, daily["inflow"], color=BLUE, lw=1.2, label="Inflow R + N (decomposition)")
    ax[0].plot(daily.index, daily["outflow_obs"], color=ORANGE, lw=1.2, label="Outflow (W. Lebanon − 1.039 × White)")
    ax[0].set(title="Daily mean flow at Wilder", ylabel="cfs")
    ax[0].legend(frameon=False)

    ax[1].plot(daily.index, daily["resid"] * 24 / plant["model"]["v_max"], color=BLUE, lw=0.8)
    for y in (-1, 1):
        ax[1].axhline(y, color=GRAY, lw=1, ls="--")
    ax[1].axhline(0, color=GRAY, lw=0.8)
    ax[1].set(title="Daily residual as a fraction of the storage band (dashed = full band)",
              ylabel="(inflow − outflow) × 24 h / band")

    m = daily["resid"].groupby(daily.index.month).mean()
    ax[2].bar(m.index, m.values, color=BLUE, width=0.7)
    ax[2].axhline(0, color=GRAY, lw=0.8)
    for y in (-cap, cap):
        ax[2].axhline(y, color=GRAY, lw=1, ls="--")
    ax[2].set(title="Mean daily residual by month (dashed = full band in one day)", ylabel="cfs",
              xticks=range(1, 13), xlabel="Month")

    for a in ax:
        a.grid(alpha=0.2)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "data_check.png", dpi=150)


if __name__ == "__main__":
    main()
