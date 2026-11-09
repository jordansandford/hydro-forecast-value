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

## Layout

```
config/<plant>.yaml   plant parameters with sources (one file per plant)
hydro/                library code
  config.py           load a plant config and derive model units
```

Data fetching, the model, the rolling simulation and the toy example are in progress (PLAN.md §10).
