"""Sensitivity checks on one storm period (exploratory).

Usage (from the repo root):
    python -m scripts.run_sensitivity config/wilder.yaml [--storm 2025-10-31]

  μ check:        water value μ × {0.5, 1, 1.5}. How much do the realized schedule and the
                  persistence loss move? (Ending storage is always valued at the base μ.)
  storage sweep:  pond volume × {0.25, 0.5, 1, 2, 4, 8}, same elevation band. How does the
                  persistence loss change with days of storage?

Writes results/sensitivity/<storm>/mu.csv and storage.csv.
"""

import argparse
import copy

import pandas as pd

from hydro.inputs import build_hourly
from hydro.plant import load_plant
from hydro.settings import RESULTS
from hydro.simulate import period_metrics, run_rolling
from scripts.run_toy import DATA_END, DATA_START, PERIOD_D, PRE_D, WINDOW_D

MU_SCALES = [0.5, 1.0, 1.5]
STORAGE_SCALES = [0.25, 0.5, 1, 2, 4, 8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--storm", default="2025-10-31")
    args = ap.parse_args()
    plant = load_plant(args.config)
    df = build_hourly(plant, DATA_START, DATA_END)
    start = pd.Timestamp(args.storm) - pd.Timedelta(days=PRE_D)
    end = start + pd.Timedelta(days=PERIOD_D - 1)
    out = RESULTS / "sensitivity" / args.storm
    out.mkdir(parents=True, exist_ok=True)

    mu = mu_check(plant, df, start, end)
    mu.to_csv(out / "mu.csv", index=False)
    print("\tμ check (schedule change = Σ|q − q_base| / Σ q_base over the realized period):")
    print(mu.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    st = storage_sweep(plant, df, start, end)
    st.to_csv(out / "storage.csv", index=False)
    print("\n\tstorage sweep:")
    print(st.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


def mu_check(plant, df, start, end):
    base = {m: run_rolling(plant, df, start, end, m, WINDOW_D)[0] for m in ("perfect", "persistence")}
    rows = []
    for scale in MU_SCALES:
        runs = {m: base[m] if scale == 1.0 else run_rolling(plant, df, start, end, m, WINDOW_D, mu_scale=scale)[0]
                for m in base}
        adj = {m: period_metrics(plant, df, h)["adj_revenue"] for m, h in runs.items()}
        rows.append({
            "mu_scale": scale,
            "loss_pct": 100 * (adj["perfect"] - adj["persistence"]) / adj["perfect"],
            "gap_usd": adj["perfect"] - adj["persistence"],
            **{f"schedule_change_{m}_pct": 100 * (runs[m]["q"] - base[m]["q"]).abs().sum() / base[m]["q"].sum()
               for m in runs},
        })
    return pd.DataFrame(rows)


def storage_sweep(plant, df, start, end):
    rows = []
    mean_inflow = df.loc[start: end + pd.Timedelta(hours=23), "inflow"].mean()
    for scale in STORAGE_SCALES:
        p = scaled_storage(plant, scale)
        runs = {m: run_rolling(p, df, start, end, m, WINDOW_D)[0] for m in ("perfect", "persistence")}
        met = {m: period_metrics(p, df, h) for m, h in runs.items()}
        rows.append({
            "storage_scale": scale,
            "days_of_storage": p["model"]["v_max"] / (24 * mean_inflow),
            "loss_pct": 100 * (met["perfect"]["adj_revenue"] - met["persistence"]["adj_revenue"]) / met["perfect"]["adj_revenue"],
            "gap_usd": met["perfect"]["adj_revenue"] - met["persistence"]["adj_revenue"],
            "forced_h_persistence": met["persistence"]["forced_h"],
            "spill_af_perfect": met["perfect"]["spill_af"],
            "spill_af_persistence": met["persistence"]["spill_af"],
        })
    return pd.DataFrame(rows)


def scaled_storage(plant, factor):
    """Copy of the plant with its pond volume scaled (same elevation band, volume per foot × factor)."""
    p = copy.deepcopy(plant)
    for key in ("cfs_h_per_ft", "v_max", "v0"):
        p["model"][key] *= factor
    return p


if __name__ == "__main__":
    main()
