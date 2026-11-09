"""USGS streamflow from the Water Data OGC API (collection "continuous", parameter 00060, cfs).

API docs: https://api.waterdata.usgs.gov/ogcapi/v0/
One local file per site (data/raw/usgs/<site>.csv). get_flow downloads only the part of
the requested period that is not already stored, and appends it.
"""

import time

import pandas as pd
import requests

from hydro.settings import EST, HEADERS, RAW

API = "https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items"
COLUMNS = ["datetime_utc", "cfs", "approval", "qualifier"]


def get_flow(site, start, end, raw_dir=RAW / "usgs"):
    """15-min discharge for one site over [start, end], downloading only what is missing locally.

    Inputs:  site (USGS site number, str), start/end (date-like, inclusive days)
    Outputs: DataFrame [datetime_utc, cfs, approval, qualifier] for the period
             (approval is "Approved" or "Provisional").
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    # pad by a day each side so the fixed-EST days at the edges are fully covered
    lo, hi = (start - pd.Timedelta(days=1)).tz_localize("UTC"), (end + pd.Timedelta(days=2)).tz_localize("UTC")

    path = raw_dir / f"{site}.csv"
    stored = load_raw(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    missing = _missing_ranges(stored["datetime_utc"], lo, hi)
    if missing:
        new = [fetch(site, a, b) for a, b in missing]
        stored = pd.concat([d for d in (stored, *new) if not d.empty])
        stored["datetime_utc"] = pd.to_datetime(stored["datetime_utc"], utc=True)
        stored = stored.drop_duplicates("datetime_utc", keep="last").sort_values("datetime_utc").reset_index(drop=True)
        raw_dir.mkdir(parents=True, exist_ok=True)
        stored.to_csv(path, index=False)
        print(f"\tUSGS {site}: fetched {sum(len(n) for n in new):,} rows; {len(stored):,} stored", flush=True)

    t = stored["datetime_utc"]
    return stored[(t >= lo) & (t < hi)].reset_index(drop=True)


def fetch(site, start, end):
    """Download 15-min discharge in [start, end) (UTC timestamps), one calendar year per request.

    Outputs: DataFrame [datetime_utc, cfs, approval, qualifier]; NaN cfs where USGS gives no value.
    """
    rows = []
    for a, b in _year_chunks(start, end):
        url = API
        params = {"monitoring_location_id": f"USGS-{site}", "parameter_code": "00060",
                  "time": f"{a:%Y-%m-%dT%H:%M:%SZ}/{b:%Y-%m-%dT%H:%M:%SZ}", "f": "json", "limit": 50000,
                  "properties": "time,value,approval_status,qualifier", "skipGeometry": "true"}
        while url:  # follow "next" links if a year spans more than one page
            page = _get_json(url, params)
            for f in page["features"]:
                p = f["properties"]
                rows.append((p["time"], p["value"], p["approval_status"], "|".join(p["qualifier"] or [])))
            url = next((link["href"] for link in page["links"] if link["rel"] == "next"), None)
            params = None  # the next link already carries the query

    df = pd.DataFrame(rows, columns=COLUMNS)
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
    df["cfs"] = pd.to_numeric(df["cfs"], errors="coerce")
    df = df[(df["datetime_utc"] >= start) & (df["datetime_utc"] < end)]
    return df.drop_duplicates("datetime_utc").sort_values("datetime_utc").reset_index(drop=True)


def load_raw(path):
    """Read a stored site file."""
    df = pd.read_csv(path, dtype={"approval": str, "qualifier": str})
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
    return df


def to_hourly(df):
    """Average 15-min values into hour-beginning bins on a naive fixed-EST index.

    Outputs: DataFrame indexed by hour with
             cfs       mean of the valid values in the hour (NaN if none)
             approved  True if every value in the hour is USGS-approved
    """
    t = df["datetime_utc"].dt.tz_convert(EST).dt.tz_localize(None).dt.floor("h")
    g = pd.DataFrame({"t": t, "cfs": df["cfs"], "approved": df["approval"] == "Approved"}).groupby("t")
    out = pd.DataFrame({"cfs": g["cfs"].mean(), "approved": g["approved"].all()})
    out = out.reindex(pd.date_range(out.index.min(), out.index.max(), freq="h"))
    out["approved"] = out["approved"].astype("boolean").fillna(False).astype(bool)
    return out


def _missing_ranges(times, lo, hi, tol=pd.Timedelta(days=1)):
    """Parts of [lo, hi) not covered by the stored data's [first, last] span (gaps inside are kept as is)."""
    if times.empty:
        return [(lo, hi)]
    first, last = times.min(), times.max()
    ranges = []
    if first - lo > tol:
        ranges.append((lo, first))
    if hi - last > tol:
        ranges.append((last + pd.Timedelta(minutes=1), hi))
    return ranges


def _year_chunks(start, end):
    """Split [start, end) into pieces that each stay within one calendar year."""
    a = start
    while a < end:
        b = min(end, pd.Timestamp(year=a.year + 1, month=1, day=1, tz="UTC"))
        yield a, b
        a = b


def _get_json(url, params, retries=4):
    """GET with retries on rate limiting and server errors."""
    for attempt in range(retries):
        r = requests.get(url, params=params, headers=HEADERS, timeout=180)
        if r.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
            time.sleep(5 * 2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
