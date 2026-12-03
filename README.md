# Value of River Forecasts for Hydropower Operations

15.S09 Optimization of Energy Systems (MIT, Fall 2026) course project.

A price-taking reservoir hydro plant commits each day's hourly turbine schedule from a
7-day look-ahead LP, solved on a rolling window against an inflow forecast. The schedule
then plays out against actual inflow and is settled as in the market: the schedule is paid the
day-ahead price, and any deviation from it the real-time price. Comparing revenue under persistence, the National Water
Model and perfect foresight measures what a better forecast is worth. The first test case is
Wilder Dam (Connecticut River, NH/VT, ISO-NE).

## Setup

Python 3.12 (see `.python-version`).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The solver is HiGHS, installed via `highspy`; no license needed.

## Data

Raw data is downloaded automatically the first time it is needed and stored in `data/raw/`
(one file per USGS gauge and per ISO-NE price node). Later runs fetch only missing dates.

- Flow: USGS Water Data API (`api.waterdata.usgs.gov/ogcapi/v0`), 15-min discharge
- Prices: ISO-NE public day-ahead and final real-time LMP reports, by node. The real-time reports
  are complete from 2018-07-01, so a run settled at both prices cannot start before then
- Forecasts: NOAA National Water Model medium-range forecasts from the public archive on Google
  Cloud, read with HTTP range requests (only the streamflow chunk of each file is downloaded)

## Reproduce

Run from the repo root:

```bash
python -m scripts.check_inputs config/wilder.yaml   # build inputs, data sense checks
python -m scripts.check_model                       # hand-solved model sense checks

# storm week: three forecasts, with and without the recreational release; then its figure
python -m scripts.run config/wilder.yaml --start 2025-10-30 --end 2025-11-05 \
    --forecast perfect persistence nwm --releases on off --hourly
python -m scripts.figures config/wilder.yaml hourly

# base case: water years 2019-2026 in one run, perfect foresight vs persistence; then the loss
# by water year
python -m scripts.run config/wilder.yaml --name base
python -m scripts.figures config/wilder.yaml years --name base

# one year; then the daily revenue gap
python -m scripts.run config/wilder.yaml --start 2024-01-01 --end 2024-12-31
python -m scripts.figures config/wilder.yaml daily

# what the settlement rule is worth: the base beside the same run with every hour paid the
# day-ahead price
python -m scripts.run config/wilder.yaml --settlement two-settlement day-ahead --name settlement

# what the decision time is worth: the base, whose schedules are fixed at 10:00 the day before,
# beside the same run with schedules fixed at midnight
python -m scripts.run config/wilder.yaml --lead-h 14 0 --name lead

# pond size: the plant's own pond, then ponds from none (run-of-river) to 20 days of mean
# inflow added to the same run; then the loss against pond size, with its table by water year,
# kind of day and season
python -m scripts.run config/wilder.yaml --name storage
python -m scripts.run config/wilder.yaml --name storage \
    --storage-days 0 0.1 0.25 0.5 1 1.5 2 3 4 5 7 10 15 20
python -m scripts.figures config/wilder.yaml sweep --name storage

# the same sweep planned 30 days ahead: the forecasts cover the first 7 days of each window and
# every case plans the rest on the seasonal mean inflow, so a large pond is not run on a
# one-week view
python -m scripts.run config/wilder.yaml --name storage_tail --window-days 30
python -m scripts.run config/wilder.yaml --name storage_tail --window-days 30 \
    --storage-days 0 0.01 0.02 0.05 0.1 0.25 0.5 1 1.5 2 3 3.5 4 5 6 7 8 10 12 15 20 30 50 100
python -m scripts.figures config/wilder.yaml sweep --name storage_tail
```

Any list-valued flag is crossed with the others. Each run prints its table and writes
`results/<name>.csv` (one row per case) and `results/<name>_daily.csv`; `--hourly` adds
`results/<name>_hourly.csv`. Running a name again adds the cases it does not hold yet and keeps
the rest; `--overwrite` starts it afresh. Without `--name` the name is `scratch`, which the next
run replaces. Cases run side by side, one per processor core. `python -m scripts.run -h` lists
the flags.

## Layout

```
config/<plant>.yaml   plant parameters with sources (one file per plant)
hydro/                library code
  settings.py         modelling choices that are not plant parameters: the base case and the fixed choices
  plant.py            load a plant config and derive model units
  sources/            data downloads (usgs.py, isone.py, nwm.py)
  inputs.py           build a plant's hourly inputs
  forecasts.py        perfect, persistence and NWM inflow forecasts
  model.py            one planning window LP
  simulate.py         rolling-horizon operation and real-time step
  results.py          a run's tables of cases and days, and the scoring that compares cases
scripts/              run.py (simulate cases), figures.py, and the two checks; logic lives in hydro/
data/raw/             downloaded data
results/              tables and figures, named after the run they come from
```
