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

The raw data behind the results is in `data/raw/`: one file per USGS gauge and per ISO-NE price
node, and one table of NWM forecasts. A run downloads only the dates that are not stored. USGS
revises its recent record, so a fresh download of the same dates can differ from the stored files.

- Flow: USGS Water Data API (`api.waterdata.usgs.gov/ogcapi/v0`), 15-min discharge
- Prices: ISO-NE public day-ahead and final real-time LMP reports, by node. The real-time reports
  are complete from 2018-07-01, so a run settled at both prices cannot start before then
- Forecasts: NOAA National Water Model medium-range forecasts from the public archive on Google
  Cloud, read with HTTP range requests (only the streamflow block of each file is downloaded)

## Run

Run from the repo root.

```bash
python -m scripts.check_inputs config/wilder.yaml   # build inputs, data sense checks
python -m scripts.check_model                       # hand-solved model sense checks

# the base case: water years 2019-2026, perfect foresight beside persistence; then its loss by
# water year
python -m scripts.run config/wilder.yaml --name base
python -m scripts.figures config/wilder.yaml years --name base

# change a setting: a flag overrides the base case for one run, here schedules fixed at midnight
python -m scripts.run config/wilder.yaml --name midnight --lead-h 0

# sweep a setting: a flag given several values runs each, here pond sizes in days of mean inflow;
# then every case's loss by kind of day, and the loss against pond size drawn from it. A pond of
# more than about a day of storage needs the 30-day window: on the base's 7 days a plan cannot
# see far enough to use it, and the result measures the window, not the forecast
python -m scripts.run config/wilder.yaml --name ponds --window-days 30 --storage-days 0.1 0.5 2 10
python -m scripts.figures config/wilder.yaml segments --name ponds
python -m scripts.figures config/wilder.yaml pond --name ponds

# the National Water Model forecast beside the other two, as published and shifted to the gauge;
# then every case's loss by water year, kind of day, season and model version
python -m scripts.run config/wilder.yaml --name nwm --forecast perfect persistence nwm nwm-shifted
python -m scripts.figures config/wilder.yaml segments --name nwm

# recreational releases on Saturdays of the plant's release season, beside none: the difference in
# revenue is what the releases cost
python -m scripts.run config/wilder.yaml --name releases --release-on none saturday

# release days the plan chooses, each announced three days ahead. --release-on names the days a
# release may fall on, --release-pick how many each period owes, and --release-period-weeks how long
# a period is: 1 is each week, 4 each four weeks from the week the season starts in, 0 the whole
# season. Here one a week on Saturday or Sunday, then twenty over the season on any of them
python -m scripts.run config/wilder.yaml --name releases --release-on saturday+sunday --release-pick 1 \
    --release-notice-days 3
python -m scripts.run config/wilder.yaml --name releases --release-on saturday+sunday --release-pick 20 \
    --release-period-weeks 0 --release-notice-days 3

# a storm week with every hour kept; then its figure
python -m scripts.run config/wilder.yaml --start 2025-10-30 --end 2025-11-05 \
    --forecast perfect persistence nwm --hourly
python -m scripts.figures config/wilder.yaml hourly
```

The base case is in `hydro/settings.py`, one line per setting; `python -m scripts.run -h` and
`python -m scripts.figures -h` list the flags and the figures. Flags given several values are
crossed. A run prints its table and writes `results/<name>.csv` (one row per case) and
`results/<name>_daily.csv`; `--hourly` adds `results/<name>_hourly.csv`. Running a name again adds
the cases it does not hold yet and keeps the rest; `--overwrite` starts it afresh. Without `--name`
the name is `scratch`, which the next run replaces. Cases run side by side, one per processor core.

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
  releases.py         recreational releases: their calendar, what each period owes, and the value of one made now
  simulate.py         rolling-horizon operation and real-time step
  results.py          a run's tables of cases and days, and the scoring that compares cases
scripts/              run.py (simulate cases), figures.py, and the checks; logic lives in hydro/
data/raw/             downloaded data
results/              tables and figures, named after the run they come from
```
