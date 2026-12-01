"""The study's numeric modelling choices that are not plant parameters, then repo paths and HTTP headers.

Plant parameters are in config/<plant>.yaml. Choices that are structure, not numbers (the real-time
step, the rule hierarchy), are in the code that makes them.
"""

from pathlib import Path

# The base case: the default of each scripts/run.py flag. A flag overrides it for one run.
BASE = {
    "forecast": ["perfect", "persistence"],  # the cases a run compares
    "releases": "off",     # "on" adds the recreational releases on the plant's calendar
    "window_days": 7,      # planning window of each daily solve
    "mu_scale": 1.0,       # multiplies the water value μ in the solves
    "storage_scale": 1.0,  # multiplies the pond volume per foot
}

# Fixed choices: stated, not swept.
COMMIT_H = 24            # hours of each daily solve that are committed and played out
MU_LOOKBACK_DAYS = 365   # μ is η × the mean day-ahead LMP over this many days before a solve
PERSISTENCE_H = 24       # persistence averages this many hours before the forecast is made
POND_START = 0.5         # every case starts with the pond at this fraction of the band
STORM_RISE_QUANTILE = 0.95  # a storm day's rise in daily mean natural inflow is in the top 5% of days
STORM_DAYS_BEFORE, STORM_DAYS_AFTER = 1, 3  # the storm window around each storm day
MAX_GAP_H = 12  # gauge gaps up to this long are interpolated (USGS estimates for iced periods
                # come up to 12 h apart); longer gaps stay NaN
RECORD_START, RECORD_END = "2016-01-01", "2026-10-31"  # the record that inputs are built on; ISO-NE's
                                                       # daily price files start 2016-01-01
EST = "Etc/GMT+5"  # all times are naive fixed EST (UTC-5) all year, no DST (POSIX sign is inverted)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"  # downloaded data, fetched automatically when missing
RESULTS = ROOT / "results"
HEADERS = {"User-Agent": "mit-15s09-class-project"}
