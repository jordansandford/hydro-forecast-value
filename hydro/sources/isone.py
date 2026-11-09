"""ISO-NE hourly LMPs from the public daily CSV reports (one file per day, all nodes).

Files are ~2.5 MB each, so only the requested node's rows are kept, and fetching is
resumable: days already in the cache file are skipped.
"""

import csv
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from hydro.sources import EST, HEADERS

URLS = {
    "da": "https://www.iso-ne.com/histRpts/da-lmp/WW_DALMP_ISO_{d}.csv",
    "rt": "https://www.iso-ne.com/histRpts/rt-lmp/lmp_rt_final_{d}.csv",  # not yet tested
}
COLUMNS = ["date", "he", "node_id", "lmp"]


def fetch_day(node_id, day, market="da", retries=4):
    """Rows for one node and one operating day.

    Inputs:  node_id (int), day (date-like), market "da" or "rt"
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


def fetch_lmp(node_id, start, end, market, cache_path, threads=3):
    """Fetch every day in [start, end] not already in cache_path, appending as it goes.

    Outputs: DataFrame of all cached rows [date, he, node_id, lmp] for this node.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    have = set(load_raw(cache_path)["date"]) if cache_path.exists() else set()
    days = [d for d in pd.date_range(start, end, freq="D") if d.strftime("%Y%m%d") not in have]
    print(f"\tISO-NE {market} node {node_id}: {len(have)} days cached, {len(days)} to fetch", flush=True)

    new_file = not cache_path.exists()
    with open(cache_path, "a", newline="") as f, ThreadPoolExecutor(threads) as ex:
        w = csv.writer(f)
        if new_file:
            w.writerow(COLUMNS)
        for i, rows in enumerate(ex.map(lambda d: fetch_day(node_id, d, market), days), 1):
            w.writerows(rows)
            if i % 100 == 0:
                f.flush()
                print(f"\t  {i}/{len(days)}", flush=True)
    return load_raw(cache_path)


def load_raw(path):
    """Read a cache file written by fetch_lmp."""
    return pd.read_csv(path, dtype={"date": str, "he": str})


def to_hourly(raw):
    """Convert hour-ending prevailing-time rows to an hour-beginning series on a naive fixed-EST index.

    Each operating day starts at local midnight (America/New_York). Its rows, in order
    (HE 01, 02, 02X, 03, ...), are consecutive elapsed hours from that midnight, which
    handles 23-, 24- and 25-hour DST days without special cases.
    """
    df = raw.copy()
    df["order"] = df["he"].str[:2].astype(int) + df["he"].str.endswith("X") * 0.5
    df = df.sort_values(["date", "order"]).drop_duplicates(["date", "he"])
    midnight = pd.to_datetime(df["date"]).dt.tz_localize("America/New_York")
    elapsed = df.groupby("date").cumcount()
    t = (midnight + pd.to_timedelta(elapsed, unit="h")).dt.tz_convert(EST).dt.tz_localize(None)
    s = pd.Series(df["lmp"].to_numpy(), index=pd.DatetimeIndex(t), name="lmp").sort_index()
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="h"))
