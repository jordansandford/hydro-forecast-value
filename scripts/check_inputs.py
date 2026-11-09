"""Build the hourly input table and run the sense checks on the inflow decomposition (PLAN.md §3).
Raw data is downloaded automatically if it is not stored locally.

Usage (from the repo root):
    python -m scripts.check_inputs config/wilder.yaml [--start 2022-12-01] [--end 2026-10-31]

Writes:
    data/processed/<plant>_hourly.csv          model inputs
    results/data_check/daily_balance.csv       daily water-balance residuals
    results/data_check/lag_scan_<site>.csv     lag correlation for lagged components
    results/data_check/toy_candidates.csv      candidate toy periods (moderate storms)
    figures/data_check.png                     inflow vs outflow, residuals, monthly bias
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from hydro.settings import FIGURES, RESULTS
from hydro.plant import load_plant
from hydro.inputs import build_hourly, check_balance, forecast_columns, lag_scan, load_gauge, save_hourly

OUT = RESULTS / "data_check"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"

# Toy-period screen: summer/fall, moderate storm (PLAN.md §1)
SEASON = range(6, 11)                 # Jun-Oct
PEAK_RANGE = (8000, 11700)            # peak total inflow in the period (cfs)
PERIOD_D, WARMUP_D, WINDOW_D = 7, 3, 7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--start", default="2022-12-01")
    ap.add_argument("--end", default="2026-10-31")
    args = ap.parse_args()
    plant = load_plant(args.config)
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    df = build_hourly(plant, args.start, args.end)
    print(f"\twrote {save_hourly(df, plant).relative_to(RESULTS.parent)}")
    fc = forecast_columns(plant)
    df["forecastable"] = df[fc].sum(axis=1)
    summarize(df, fc)

    for c in plant["inflow"]["components"]:
        if c["lag_h"] > 0:
            scan = lag_scan(load_gauge(c["site"], args.start, args.end)["cfs"], df["outflow_obs"])
            scan.to_csv(OUT / f"lag_scan_{c['site']}.csv", index_label="lag_h")
            print(f"\tlag scan {c['name']}: best {scan.idxmax()} h (corr {scan.max():.2f}); "
                  f"configured {c['lag_h']} h (corr {scan[c['lag_h']]:.2f})")

    daily = check_balance(df, plant)
    daily.to_csv(OUT / "daily_balance.csv")
    report_balance(daily, plant)

    cands = toy_candidates(df)
    cands.to_csv(OUT / "toy_candidates.csv", index=False)
    print("\ttoy candidates (top 8):")
    print(cands.head(8).to_string(index=False, float_format=lambda x: f"{x:,.1f}"))

    plot(daily, plant)
    print("\twrote figures/data_check.png")


def summarize(df, fc):
    print(f"\tperiod {df.index.min()} -> {df.index.max()} ({len(df):,} h)")
    print("\tmissing (% of hours): " + ", ".join(f"{c} {df[c].isna().mean():.1%}"
                                             for c in df.columns if c not in ("approved", "forecastable")))
    print(f"\tapproved hours: {df['approved'].mean():.1%}")
    print("\tscales: " + ", ".join(f"{n} {s:.3f}" for n, s in df.attrs["scales"].items()))
    ok = df["inflow"].notna()
    share = df.loc[ok, "forecastable"].mean() / df.loc[ok, "inflow"].mean()
    summer = ok & df.index.month.isin(SEASON)
    share_s = df.loc[summer, "forecastable"].mean() / df.loc[summer, "inflow"].mean()
    print(f"\tforecast share of inflow ({'+'.join(fc)}): all {share:.1%}, Jun-Oct {share_s:.1%}")


def report_balance(daily, plant):
    r = daily["resid"]
    cap = plant["model"]["v_max"] / 24
    print(f"\tdaily residual (inflow - outflow, cfs): signed mean {r.mean():,.0f}; "
          f"|r| median {r.abs().median():,.0f}, p90 {r.abs().quantile(0.9):,.0f}; band = {cap:,.0f} cfs over a day")
    print(f"\tdays within band: {daily['within_band'].mean():.1%} of {len(daily):,} complete days")
    m = r.groupby(r.index.month).mean()
    print("\tmonthly mean residual (cfs): " + ", ".join(f"{i}:{v:,.0f}" for i, v in m.items()))


def toy_candidates(df):
    """Rank 7-day periods with a moderate surge in forecast inflow and clean data.

    Each candidate needs approved, complete data for warm-up + period + look-ahead window.
    surge = max forecastable flow in the period / its median over the warm-up days.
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
        rows.append({"start": start.date(), "peak_inflow": peak, "peak_forecastable": per["forecastable"].max(),
                     "surge": per["forecastable"].max() / warm["forecastable"].median(),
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
    daily = daily.asfreq("D")  # gaps show as breaks, not straight lines
    fig, ax = plt.subplots(3, 1, figsize=(10, 9))

    ax[0].plot(daily.index, daily["inflow"], color=BLUE, lw=1.2, label="Inflow (sum of components)")
    ax[0].plot(daily.index, daily["outflow_obs"], color=ORANGE, lw=1.2, label="Observed outflow (validation gauges)")
    ax[0].set(title=f"Daily mean flow at {plant['name'].title()}", ylabel="cfs")
    ax[0].legend(frameon=False)

    ax[1].plot(daily.index, daily["resid"] / cap, color=BLUE, lw=0.8)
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
    fig.savefig(FIGURES / "data_check.png", dpi=150)


if __name__ == "__main__":
    main()
