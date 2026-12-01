"""Simulate one plant over one period, for every combination of the list-valued flags. A flag left
out takes its base-case value from hydro/settings.py.

Each run writes results/<name>.csv (one row per case) and results/<name>_hourly.csv. The default
name is scratch, so an unnamed run replaces the one before it.
"""

import argparse
import itertools

import pandas as pd

from hydro.forecasts import FORECASTS
from hydro.inputs import build_inputs
from hydro.plant import load_plant
from hydro.settings import BASE, RECORD_END, RECORD_START, RESULTS
from hydro.simulate import SETTINGS, loss_vs_perfect, run_case


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--start", required=True, help="first simulated day")
    ap.add_argument("--end", required=True, help="last simulated day")
    ap.add_argument("--forecast", nargs="+", default=BASE["forecast"], choices=FORECASTS)
    ap.add_argument("--releases", nargs="+", default=[BASE["releases"]], choices=["on", "off"],
                    help="recreational releases on the plant's calendar")
    ap.add_argument("--window-days", nargs="+", type=int, default=[BASE["window_days"]])
    ap.add_argument("--mu-scale", nargs="+", type=float, default=[BASE["mu_scale"]])
    ap.add_argument("--storage-scale", nargs="+", type=float, default=[BASE["storage_scale"]])
    ap.add_argument("--name", default="scratch", help="results file name; give one to keep a run")
    args = ap.parse_args()

    inputs = build_inputs(load_plant(args.config), RECORD_START, RECORD_END)
    rows, hourly = [], {}
    for storage_scale in args.storage_scale:
        plant = load_plant(args.config, storage_scale)
        for releases, window_days, mu_scale, forecast in itertools.product(
                args.releases, args.window_days, args.mu_scale, args.forecast):
            row, hourly[len(rows)] = run_case(plant, inputs, args.start, args.end, forecast,
                                              window_days, releases == "on", mu_scale)
            rows.append(row)
            print(f"\tcase {len(rows) - 1} done in {row['wall_s']:.0f} s", flush=True)

    table = loss_vs_perfect(pd.DataFrame(rows))
    table.index.name = "case"
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / f"{args.name}.csv")
    pd.concat(hourly, names=["case"]).to_csv(RESULTS / f"{args.name}_hourly.csv")

    constant = [c for c in SETTINGS if table[c].nunique() == 1]
    print("\n\t" + ", ".join(f"{c}={table[c].iloc[0]}" for c in constant))
    print(table.drop(columns=constant).to_string(float_format=lambda x: f"{x:,.2f}"))


if __name__ == "__main__":
    main()
