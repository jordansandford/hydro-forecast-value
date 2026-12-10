"""Simulate one plant over one period, for every combination of the list-valued flags. A flag left
out takes its base-case value from hydro/settings.py.

A run is results/<name>.csv (one row per case) and results/<name>_daily.csv.gz (one row per case
and day); --hourly adds results/<name>_hourly.csv.gz. Running a name again adds the cases it does
not hold and leaves the others as they are; --overwrite starts it afresh. The default name is
scratch, which every run replaces.
"""

import argparse
import itertools
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from hydro.forecasts import FORECASTS, NWM_FORECASTS, fetch_nwm
from hydro.inputs import mean_inflow
from hydro.plant import load_plant
from hydro.results import SETTINGS, add_rows, case_settings, loss_vs_perfect, read_cases, run_case
from hydro.settings import BASE, RESULTS
from hydro.simulate import SETTLEMENTS, WHOLE_PERIOD, inputs_for_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="plant config, such as config/wilder.yaml")
    ap.add_argument("--start", default=BASE["start"], help="first simulated day")
    ap.add_argument("--end", default=BASE["end"], help="last simulated day")
    ap.add_argument("--forecast", nargs="+", default=BASE["forecast"], choices=[*FORECASTS, WHOLE_PERIOD],
                    help=f"{WHOLE_PERIOD} is one LP over the whole period, the bound a rolling plan is measured against")
    ap.add_argument("--release-on", nargs="+", default=[BASE["release_on"]],
                    help='days of the week with a recreational release in the plant\'s season, joined by "+"; none for no releases')
    ap.add_argument("--release-cfs", nargs="+", type=float, default=[BASE["release_cfs"]],
                    help="flow a release holds; the plant's own if left out")
    ap.add_argument("--release-start-h", nargs="+", type=int, default=[BASE["release_start_h"]],
                    help="hour of the day (EST) a release starts; the plant's own if left out")
    ap.add_argument("--release-length-h", nargs="+", type=int, default=[BASE["release_length_h"]],
                    help="hours a release lasts; the plant's own if left out")
    ap.add_argument("--release-pick", nargs="+", type=int, default=[BASE["release_pick"]],
                    help="releases a period owes among its --release-on days, chosen by each plan; every one if left out")
    ap.add_argument("--release-period-weeks", nargs="+", type=int, default=[BASE["release_period_weeks"]],
                    help="weeks in a period, counted from the week the season starts in; 0 is the whole season")
    ap.add_argument("--release-psi", nargs="+", default=[BASE["release_psi"]], choices=["ratio", "mean"],
                    help="value of a release made now, for a period that runs past the window: the cost below which "
                         "the share of past releases still owed falls, or their mean")
    ap.add_argument("--release-notice-days", nargs="+", type=int, default=[BASE["release_notice_days"]],
                    help="days before a chosen release day's schedule is fixed that it is announced")
    ap.add_argument("--error-scale", nargs="+", type=float, default=[BASE["error_scale"]],
                    help="multiplies each forecast's error: 1 is the forecast as made, 0 perfect foresight")
    ap.add_argument("--window-days", nargs="+", type=int, default=[BASE["window_days"]], help="days each daily solve plans")
    ap.add_argument("--forecast-days", nargs="+", type=int, default=[BASE["forecast_days"]],
                    help="days of each window the forecast covers; a longer window sees the seasonal mean inflow after them")
    ap.add_argument("--known-days", nargs="+", type=int, default=[BASE["known_days"]],
                    help="days of each window over which upstream releases are known; their seasonal mean after them")
    ap.add_argument("--price-days", nargs="+", type=int, default=[BASE["price_days"]],
                    help="days of each window whose prices a plan sees, the past year's mean price after them; "
                         "the whole window if left out")
    ap.add_argument("--forecast-components", nargs="+", default=[BASE["forecast_components"]],
                    help='inflow components a forecast must predict, joined by "+", the rest being known; '
                         "those the plant config marks if left out")
    ap.add_argument("--mu-scale", nargs="+", type=float, default=[BASE["mu_scale"]],
                    help="multiplies the water value μ in the solves")
    ap.add_argument("--storm-scale", nargs="+", type=float, default=[BASE["storm_scale"]],
                    help="multiplies the storm part of natural inflow in the storm windows of June to February")
    ap.add_argument("--spring-storm-scale", nargs="+", type=float, default=[BASE["spring_storm_scale"]],
                    help="the same in the storm windows of March to May")
    ap.add_argument("--storage-days", nargs="+", type=float, default=[BASE["storage_days"]],
                    help="pond volume in days of mean inflow (0 is run-of-river); the plant's own if left out")
    ap.add_argument("--lead-h", nargs="+", type=int, default=[BASE["lead_h"]],
                    help="hours before a day starts that its schedule is fixed")
    ap.add_argument("--settlement", nargs="+", default=[BASE["settlement"]], choices=SETTLEMENTS,
                    help="how revenue is settled; day-ahead needs no real-time prices")
    ap.add_argument("--name", default="scratch", help="results file name; give one to keep a run")
    ap.add_argument("--overwrite", action="store_true", help="discard the cases the named run already holds")
    ap.add_argument("--hourly", action="store_true", help="also write every hour of every case")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1), help="cases simulated at once")
    args = ap.parse_args()

    paths = {table: RESULTS / f"{args.name}{ending}" for table, ending in [("cases", ".csv"), ("daily", "_daily.csv.gz"), ("hourly", "_hourly.csv.gz")]}
    if args.overwrite or args.name == "scratch":
        for path in paths.values():
            path.unlink(missing_ok=True)
    table = read_cases(paths["cases"]) if paths["cases"].exists() else pd.DataFrame(columns=SETTINGS)
    if not set(SETTINGS) <= set(table.columns):
        raise SystemExit(f"{paths['cases']} does not identify its cases by {SETTINGS}; --overwrite replaces it")
    if args.hourly and len(table) and not paths["hourly"].exists():
        raise SystemExit(f"the cases in {paths['cases']} were written without their hours; --overwrite replaces them")
    held = set(table[SETTINGS].itertuples(index=False, name=None))

    inflow_cfs = mean_inflow(load_plant(args.config))
    new = []
    rivers = list(itertools.product(args.storm_scale, args.spring_storm_scale))
    for storage_days, river in itertools.product(args.storage_days, rivers):
        plant = load_plant(args.config, storage_days, inflow_cfs, *river)
        for (settlement, lead_h, release, window_days, forecast_days, known_days, price_days, components, mu_scale,
             forecast, error_scale) in itertools.product(
                args.settlement, args.lead_h,
                itertools.product(args.release_on, args.release_cfs, args.release_start_h, args.release_length_h,
                                  args.release_pick, args.release_period_weeks, args.release_notice_days, args.release_psi),
                args.window_days, args.forecast_days, args.known_days,
                args.price_days, args.forecast_components, args.mu_scale, args.forecast, args.error_scale):
            case = case_settings(plant, args.start, args.end, forecast, error_scale, window_days, forecast_days, known_days,
                                 price_days, components, *release, mu_scale, lead_h, settlement)
            # Two flag values can name one case: components in another order, any error scale of perfect
            # foresight, any release flow with no releases, any notice with no day to choose.
            if tuple(case.values()) not in held:
                held.add(tuple(case.values()))
                new.append((plant, case, river))
    print(f"\t{len(new)} cases to simulate, {len(held) - len(new)} already in {paths['cases'].name}", flush=True)

    RESULTS.mkdir(exist_ok=True)
    failed = []
    if new:
        inputs = {river: inputs_for_run(load_plant(args.config, None, None, *river), args.start, args.end,
                                        max(args.window_days), max(args.lead_h)) for river in {river for _, _, river in new}}
        if any(case["forecast"] in NWM_FORECASTS for _, case, _ in new):  # before the cases start: they only read it
            fetch_nwm(load_plant(args.config), args.start, args.end, args.lead_h)
        first = int(table.index.max()) + 1 if len(table) else 0
        with ProcessPoolExecutor(max_workers=min(args.workers, len(new))) as pool:
            numbers = {pool.submit(run_case, plant, inputs[river], case): first + i for i, (plant, case, river) in enumerate(new)}
            for done in as_completed(numbers):
                number = numbers[done]
                if done.exception():  # the cases that finish after it are still written
                    failed.append(number)
                    print(f"\tcase {number} failed: {new[number - first][1]}", flush=True)
                    traceback.print_exception(done.exception())
                    continue
                row, daily, hourly = done.result()
                add_rows(paths["daily"], number, daily)
                if args.hourly:
                    add_rows(paths["hourly"], number, hourly)
                added = pd.DataFrame([row], index=[number])
                table = loss_vs_perfect(pd.concat([table, added]) if len(table) else added).sort_index()
                table.index.name = "case"
                table.to_csv(paths["cases"])
                print(f"\tcase {number} done in {row['wall_s']:.0f} s", flush=True)

    constant = [c for c in SETTINGS if table[c].nunique() == 1]
    print("\n\t" + ", ".join(f"{c}={table[c].iloc[0]}" for c in constant))
    print(table.drop(columns=constant).to_string(float_format=lambda x: f"{x:,.2f}"))
    if failed:
        raise SystemExit(f"{len(failed)} of {len(new)} cases failed and are not in {paths['cases'].name}")


if __name__ == "__main__":
    main()
