"""The study's numeric modelling choices that are not plant parameters, then repo paths and HTTP headers.

Plant parameters are in config/<plant>.yaml. Choices that are structure, not numbers (the real-time
step, the rule hierarchy), are in the code that makes them.
"""

from pathlib import Path

# The base case: the default of each scripts/run.py flag. A flag overrides it for one run.
# Past the days a plan is given, it sees each inflow component's seasonal mean and the past year's mean price.
BASE = {
    "start": "2018-10-01",                   # first simulated day; with the last, water years 2019-2026
    "end": "2026-09-30",                     # last simulated day
    "forecast": ["perfect", "persistence"],  # the cases a run compares
    "release_on": "none",                    # days of the week with a recreational release in the plant's season, joined by "+"
    "release_cfs": None,                     # flow a release holds; None is the plant's own
    "release_start_h": None,                 # hour of the day (EST) a release starts; None is the plant's own
    "release_length_h": None,                # hours a release lasts; None is the plant's own
    "release_pick": None,                    # releases a period owes among its release_on days, chosen by the plan; None is every one
    "release_period_weeks": 1,               # weeks in a period, counted from the week the season starts in; 0 is the whole season
    "release_psi": "ratio",                  # ψ of a period that runs past the window: "ratio" or the past "mean" cost (hydro.releases.release_value)
    "release_notice_days": 3,                # days before a chosen release day's schedule is fixed that it is announced
    "error_scale": 1.0,                      # multiplies a forecast's error: a plan sees actual + this × (forecast − actual)
    "window_days": 7,                        # days each daily solve plans
    "forecast_days": 7,                      # days of the window the forecast covers
    "known_days": 7,                         # days of the window upstream releases are known
    "price_days": None,                      # days of the window prices are known; None is all of it
    "forecast_components": None,             # inflow components to forecast, joined by "+"; None is the plant config's
    "mu_scale": 1.0,                         # multiplies the water value μ in the solves
    "storm_scale": 1.0,                      # multiplies the storm part of natural inflow in the storm windows of June to February
    "spring_storm_scale": 1.0,               # the same in the storm windows of March to May, which are melt surges
    "storage_days": None,                    # pond volume in days of mean inflow; None is the plant's own
    "lead_h": 14,                            # schedule fixed this long before its day: ISO-NE offers are due at 10:00
    "settlement": "two-settlement",          # deviations from the schedule at the real-time price; or "day-ahead"
}

# Fixed choices: stated, not swept.
COMMIT_H = 24                                    # hours of each daily solve that are committed and played out
MU_LOOKBACK_DAYS = 365                           # μ is η × the mean day-ahead LMP over this many days before a solve
RELEASE_COST_DAYS_AROUND = 3                     # a release's cost for ψ comes from a plan of the days this far either side of it
MISSED_RELEASE_USD = 5000                        # what a release owed and not delivered in full is counted at beside the revenue loss
PERSISTENCE_H = 24                               # persistence averages this many hours before the forecast is made
POND_START = 0.5                                 # every case starts with the pond at this fraction of the band
REFERENCE_PERIOD = ("2018-10-01", "2026-09-30")  # the days behind the storm, seasonal and mean-inflow statistics
STORM_RISE_QUANTILE = 0.95                       # a storm's rise in natural inflow from one 24 hours to the next is in the top 5%
STORM_DAYS_BEFORE, STORM_DAYS_AFTER = 1, 3       # the storm window: from before the day of steepest rise to after the day of peak flow
SPRING_MONTHS = (3, 4, 5)                        # a storm window whose natural inflow is highest in them is a melt surge
SEASONAL_SMOOTHING_DAYS = 7                      # a seasonal mean also averages days this close to the same day of the year
MAX_GAP_H = 12                                   # longest gauge gap interpolated: USGS ice estimates come up to 12 h apart
EST = "Etc/GMT+5"                                # naive fixed EST (UTC-5) all year, no DST; the POSIX sign is inverted

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"  # downloaded data, fetched automatically when missing
RESULTS = ROOT / "results"
HEADERS = {"User-Agent": "mit-15s09-class-project"}
