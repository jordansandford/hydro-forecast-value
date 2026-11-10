# Value of River Forecasts for Hydropower Operations

15.S09 Optimization of Energy Systems (MIT, Fall 2026) course project.

A price-taking reservoir hydro plant commits each day's hourly turbine schedule from a
7-day look-ahead LP, solved on a rolling window against an inflow forecast. The schedule
then plays out against actual inflow. Comparing revenue under persistence and perfect
foresight (NWM later) measures what a better forecast is worth. The first test case is
Wilder Dam (Connecticut River, NH/VT, ISO-NE).

See [PLAN.md](PLAN.md) for the current plan and modeling decisions.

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
- Prices: ISO-NE public day-ahead LMP reports, by node
- Forecasts: NOAA National Water Model medium-range forecasts from the public archive on Google
  Cloud, read with HTTP range requests (only the streamflow chunk of each file is downloaded)

## Reproduce

Run from the repo root:

```bash
python -m scripts.check_inputs config/wilder.yaml   # build inputs, data sense checks
python -m scripts.check_model                       # hand-solved model sense checks
python -m scripts.run_toy config/wilder.yaml        # toy example: storm periods, figures, summary table
python -m scripts.run_year config/wilder.yaml       # full-year run (default 2024): annual loss, solve times
python -m scripts.run_sensitivity config/wilder.yaml  # μ check and storage sweep on the toy storm
```

## Layout

```
config/<plant>.yaml   plant parameters with sources (one file per plant)
hydro/                library code
  plant.py            load a plant config and derive model units
  sources/            data downloads (usgs.py, isone.py, nwm.py)
  inputs.py           build a plant's hourly inputs; inflow decomposition checks
  forecasts.py        perfect, persistence and NWM inflow forecasts
  model.py            one planning window LP
  simulate.py         rolling-horizon operation and real-time step
scripts/              one script per result; logic lives in hydro/
data/raw/             downloaded data
```

Outputs go to `results/` and `figures/` (git-ignored for now).
