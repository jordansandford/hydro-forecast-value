"""ISO-NE hourly LMPs from the public daily CSV reports (one file per day, all nodes).

These are ISO-NE's current public reports; its web-services API needs an account, which a
reader would not have. Files are ~2.5 MB each, so only the requested node's rows are kept.
One local file per market and node (data/raw/isone/<market>_<node>.csv). get_lmp downloads
only the days not already stored, and appends them.
"""

import csv
import io
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from hydro.settings import EST, HEADERS, RAW

URLS = {
    "da": "https://www.iso-ne.com/histRpts/da-lmp/WW_DALMP_ISO_{d}.csv",
    "rt": "https://www.iso-ne.com/histRpts/rt-lmp/lmp_rt_final_{d}.csv",
}
# The first day each report is complete. ISO-NE keeps only scattered final real-time files before it.
FIRST_DAY = {"da": "2016-01-01", "rt": "2018-07-01"}
COLUMNS = ["date", "he", "node_id", "lmp"]


def get_lmp(node_id, start, end, market="da", raw_dir=RAW / "isone", threads=3):
    """Hourly LMP for one node over [start, end], downloading only the days missing locally.

    Outputs: Series on a naive fixed-EST hour-beginning index ($/MWh).
    """
    if pd.Timestamp(start) < pd.Timestamp(FIRST_DAY[market]):
        raise ValueError(f"ISO-NE has no complete {market} price files before {FIRST_DAY[market]}")
    path = raw_dir / f"{market}_{node_id}.csv"
    have = set(load_raw(path)["date"]) if path.exists() else set()
    days = [d for d in pd.date_range(start, end, freq="D") if d.strftime("%Y%m%d") not in have]

    if days:
        print(f"\tISO-NE {market} node {node_id}: fetching {len(days)} days", flush=True)
        raw_dir.mkdir(parents=True, exist_ok=True)
        new_file = not path.exists()
        with open(path, "a", newline="") as f, ThreadPoolExecutor(threads) as ex:
            w = csv.writer(f, lineterminator="\n")
            if new_file:
                w.writerow(COLUMNS)
            for i, rows in enumerate(ex.map(lambda d: fetch_day(node_id, d, market), days), 1):
                w.writerows(rows)
                if i % 100 == 0:
                    f.flush()
                    print(f"\t  {i}/{len(days)}", flush=True)

    raw = load_raw(path)
    raw = raw[raw["date"].between(pd.Timestamp(start).strftime("%Y%m%d"), pd.Timestamp(end).strftime("%Y%m%d"))]
    return to_hourly(raw)


def fetch_day(node_id, day, market="da", retries=4):
    """Rows for one node and one operating day.

    Outputs: list of (date YYYYMMDD, hour-ending label e.g. "01" or "02X", node_id, lmp $/MWh).
             23, 24 or 25 rows depending on DST. Empty list if the day could not be fetched.
    """
    ds = pd.Timestamp(day).strftime("%Y%m%d")
    url = URLS[market].format(d=ds)
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=90)
            r.raise_for_status()
            rows = [(ds, row[2], int(row[3]), float(row[6]))
                    for row in csv.reader(io.StringIO(r.content.decode("latin1")))
                    if len(row) > 6 and row[0] == "D" and row[3] == str(node_id)]
            if rows:
                return rows
        except (requests.RequestException, ValueError):
            pass  # retried below
        time.sleep(2 + 3 * attempt)
    print(f"\tFAILED {market} {ds}", flush=True)
    return []


def load_raw(path):
    """Read a stored market/node file."""
    return pd.read_csv(path, dtype={"date": str, "he": str})


def to_hourly(raw):
    """Convert hour-ending prevailing-time rows to an hour-beginning series on a naive fixed-EST index.

    Each operating day starts at local midnight (America/New_York). Its rows, in order
    (HE 01, 02, 02X, 03, ...), are consecutive elapsed hours from that midnight, which
    handles 23-, 24- and 25-hour DST days without special cases. A day with a row missing
    would shift its later hours, so the row count is checked against the day's length.
    """
    df = raw.copy()
    df["order"] = df["he"].str[:2].astype(int) + df["he"].str.endswith("X") * 0.5
    df = df.sort_values(["date", "order"]).drop_duplicates(["date", "he"])
    midnight = pd.to_datetime(df["date"]).dt.tz_localize("America/New_York")
    day_hours = ((midnight + pd.DateOffset(days=1)) - midnight) / pd.Timedelta(hours=1)
    wrong = df.groupby("date")["he"].transform("size") != day_hours
    if wrong.any():
        raise ValueError(f"ISO-NE day {df.loc[wrong, 'date'].iloc[0]} does not have one price row per hour")
    elapsed = df.groupby("date").cumcount()
    t = (midnight + pd.to_timedelta(elapsed, unit="h")).dt.tz_convert(EST).dt.tz_localize(None)
    s = pd.Series(df["lmp"].to_numpy(), index=pd.DatetimeIndex(t), name="lmp").sort_index()
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="h"))
