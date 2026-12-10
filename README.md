# Value of River Forecasts for Hydropower Operations

15.S09 Optimization of Energy Systems (MIT, Fall 2026) course project.

A price-taking reservoir hydro plant commits each day's hourly turbine schedule from a plan of
the week or more ahead, solved on a rolling window against a forecast of the river's inflow. The
schedule then plays out against actual inflow and is settled as in the market: the schedule is
paid the day-ahead price, and any deviation from it the real-time price. Comparing revenue under
three forecasts, persistence, the National Water Model and perfect foresight, measures what a
better river forecast is worth.

The study asks how that value changes with the size of the pond, the size of storms, and
recreational releases, held on a fixed calendar or on days the plan chooses. The plan is an LP,
and a MILP where it chooses release days. The plant is Wilder Dam (Connecticut River, NH/VT,
ISO-NE) over water years 2019-2026; `config/white_river.yaml` puts the same station and pond on
an unregulated river.

## Findings

A river forecast is worth most where the pond is about the size of the water the forecast gets
wrong, and little where the pond is far smaller or larger. Its value here is the revenue a plan
made on persistence loses against one made with perfect foresight.

- **Storage.** Forecast value is a hump against pond size: near zero with no pond, highest at a
  pond about twice the forecast error, and falling as the pond grows past it. The hump is two
  humps added together: ordinary days peak at a pond of 0.1 days of mean inflow, storm days at 1.5.
- **Storms.** Storm days are a quarter of the days and hold 61% of the value. With storms twice
  the size, the loss on June to February storm days rises from 3.0% to 4.0% of their revenue at
  Wilder's pond, and peaks at 5.5% at a pond of 3.5 days.
- **Releases.** A recreational release costs under $1,000, and about 40% less when the plan
  chooses the days. The rules of a release matter more than the forecast: one that starts at
  16:00 in place of 10:00 costs a third as much.
- **What the operator knows.** The National Water Model as published does worse than persistence,
  and better only once it is corrected to the gauge. What is known of the dams upstream moves
  the result more than any modelling choice.

Averaged over every day the value is small, as other studies find: 1.15% of revenue at Wilder's
pond, $96k a year.

![Loss to persistence against pond size, by kind of day and by forecast](results/storage_pond.png)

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
- Prices: ISO New England's public day-ahead and final real-time hourly LMP reports
  (`iso-ne.com/isoexpress`), kept for the plant's node only and provided as is. The real-time
  reports are complete from 2018-07-01, so a run settled at both prices cannot start before then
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

# a storm week with every hour kept; then its figure
python -m scripts.run config/wilder.yaml --start 2025-10-30 --end 2025-11-05 --hourly
python -m scripts.figures config/wilder.yaml hourly
```

The base case is in `hydro/settings.py`, one line per setting; `python -m scripts.run -h` and
`python -m scripts.figures -h` list the flags and the figures. Flags given several values are
crossed. A run prints its table and writes `results/<name>.csv` (one row per case, with every
setting that identifies it) and `results/<name>_daily.csv.gz` (one row per case and day);
`--hourly` adds `results/<name>_hourly.csv.gz`. A table or figure drawn from a run is
`results/<name>_<figure>`. Running a name again adds the cases it does not hold yet and keeps the
rest; `--overwrite` starts it afresh. Without `--name` the name is `scratch`, which the next run
replaces. Cases run side by side, on all but one processor core.

## The study

`scripts/study.sh` holds every call behind the report: the runs, then the tables and the figures
drawn from them. The runs are stored in `results/`, so `sh scripts/study.sh` simulates nothing and
redraws the tables and figures in a few minutes. With `results/` empty it is the whole study, hours
of solving on every core; its `runs` table counts the cases, solves and solve time.
`RUN=echo FIG=echo sh scripts/study.sh` lists every call without making any.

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
scripts/              run.py (simulate cases), figures.py, study.sh (every call behind the report) and the checks; logic lives in hydro/
data/raw/             downloaded data
results/              tables and figures, named after the run they come from
```
