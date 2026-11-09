"""USGS NWIS instantaneous streamflow (parameter 00060, discharge in cfs)."""

import datetime as dt
from pathlib import Path

import pandas as pd
import requests

from hydro.sources import EST, HEADERS

IV_URL = "https://nwis.waterservices.usgs.gov/nwis/iv/"


def fetch_iv(site, start, end):
    """Download 15-min discharge for one site, one calendar year per request.

    Inputs:  site (USGS site number, str), start/end (dates, inclusive)
    Outputs: DataFrame [datetime_utc, cfs, qualifiers], sorted, duplicates removed.
             Missing or flagged values (e.g. ice, equipment) are NaN cfs with their qualifier kept.
    """
    rows = []
    for a, b in _year_chunks(pd.Timestamp(start).date(), pd.Timestamp(end).date()):
        params = {"format": "json", "sites": site, "parameterCd": "00060", "startDT": a, "endDT": b}
        r = requests.get(IV_URL, params=params, headers=HEADERS, timeout=180)
        r.raise_for_status()
        for ts in r.json()["value"]["timeSeries"]:
            for block in ts["values"]:
                for v in block["value"]:
                    rows.append((v["dateTime"], v["value"], "|".join(v.get("qualifiers", []))))

    df = pd.DataFrame(rows, columns=["datetime", "cfs", "qualifiers"])
    df["datetime_utc"] = pd.to_datetime(df["datetime"], utc=True)
    df["cfs"] = pd.to_numeric(df["cfs"], errors="coerce")
    df.loc[df["cfs"] < 0, "cfs"] = float("nan")  # NWIS uses -999999 for "no data"
    df = df.drop_duplicates("datetime_utc").sort_values("datetime_utc")
    return df[["datetime_utc", "cfs", "qualifiers"]].reset_index(drop=True)


def save_raw(df, path):
    """Write fetch_iv output to CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_raw(path):
    """Read a CSV written by save_raw."""
    df = pd.read_csv(path, dtype={"qualifiers": str})
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
    return df


def to_hourly(df):
    """Average 15-min values into hour-beginning bins on a naive fixed-EST index.

    Outputs: DataFrame indexed by hour with
             cfs       mean of the valid values in the hour (NaN if none)
             approved  True if every value in the hour carries USGS qualifier "A" (approved)
    """
    t = df["datetime_utc"].dt.tz_convert(EST).dt.tz_localize(None).dt.floor("h")
    approved = df["qualifiers"].fillna("").str.split("|").map(lambda q: "A" in q)
    g = pd.DataFrame({"t": t, "cfs": df["cfs"], "approved": approved}).groupby("t")
    out = pd.DataFrame({"cfs": g["cfs"].mean(), "approved": g["approved"].all()})
    full = pd.date_range(out.index.min(), out.index.max(), freq="h")
    out = out.reindex(full)
    out["approved"] = out["approved"].astype("boolean").fillna(False).astype(bool)
    return out


def _year_chunks(start, end):
    """Split [start, end] into (first, last) date pairs, one per calendar year."""
    for year in range(start.year, end.year + 1):
        yield max(start, dt.date(year, 1, 1)), min(end, dt.date(year, 12, 31))
