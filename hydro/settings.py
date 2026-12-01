"""The study's numeric modelling choices that are not plant parameters, then repo paths and HTTP headers.

Plant parameters are in config/<plant>.yaml. Choices that are structure, not numbers (the real-time
step, the rule hierarchy), are in the code that makes them.
"""

from pathlib import Path

# The base case: the default of each scripts/run.py flag. A flag overrides it for one run.
BASE = {
    "start": "2018-10-01",  # first and last simulated day: water years 2019-2026
    "end": "2026-09-30",
    "forecast": ["perfect", "persistence"],  # the cases a run compares
    "releases": "off",     # "on" adds the recreational releases on the plant's calendar
    "window_days": 7,      # planning window of each daily solve
    "mu_scale": 1.0,       # multiplies the water value μ in the solves
    "storage_scale": 1.0,  # multiplies the pond volume per foot
    "lead_h": 14,          # hours before a day starts that its schedule is fixed, on the forecast made then and
                           # the pond level projected then: 10:00 the day before, when ISO-NE's day-ahead
                           # offers are due (10:30 since October 2020). 0 fixes it at midnight
    "settlement": "two-settlement",  # the schedule is paid the day-ahead price and the deviation from it the
                                     # real-time price; "day-ahead" pays every hour the day-ahead price
}

# Fixed choices: stated, not swept.
COMMIT_H = 24            # hours of each daily solve that are committed and played out
MU_LOOKBACK_DAYS = 365   # μ is η × the mean day-ahead LMP over this many days before a solve
PERSISTENCE_H = 24       # persistence averages this many hours before the forecast is made
POND_START = 0.5         # every case starts with the pond at this fraction of the band
STORM_RECORD = ("2018-10-01", "2026-09-30")  # the days that define a storm, whatever period a run covers:
                                             # water years 2019-2026
STORM_RISE_QUANTILE = 0.95  # a storm day's rise in daily mean natural inflow is in the top 5% of the
                            # storm record's rises
STORM_DAYS_BEFORE, STORM_DAYS_AFTER = 1, 3  # the storm window around each storm day
MAX_GAP_H = 12  # gauge gaps up to this long are interpolated (USGS estimates for iced periods
                # come up to 12 h apart); longer gaps stay NaN
EST = "Etc/GMT+5"  # all times are naive fixed EST (UTC-5) all year, no DST (POSIX sign is inverted)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"  # downloaded data, fetched automatically when missing
RESULTS = ROOT / "results"
HEADERS = {"User-Agent": "mit-15s09-class-project"}
