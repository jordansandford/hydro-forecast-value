"""NOAA National Water Model (NWM) operational medium-range forecasts for single reaches.

Source: the public NWM archive on Google Cloud (NOAA Open Data Dissemination), Sep 2018 onward:
    https://storage.googleapis.com/national-water-model/nwm.YYYYMMDD/medium_range_mem1/
        nwm.tHHz.medium_range.channel_rt_1.fLLL.conus.nc
Member 1 (deterministic), cycles 00/06/12/18 UTC, hourly leads f001-f240, streamflow in m³/s
(instantaneous at the valid time). Written for NWM v3.0 (operational from 2023-09-20).

Each file holds streamflow for all ~2.8M CONUS reaches as one compressed chunk (~1.7 MB of a
~12 MB file). We fetch only that chunk with an HTTP range request, decompress it in memory, keep
the requested reaches and discard the rest; nothing but the extracted values is written to disk.
The chunk's byte offset and the reaches' array positions are read once from a file header; each
file's chunk is checked (complete, right length) and re-located from that file's own header if not.

One local file per reach (data/raw/nwm/medium_range_mem1_<feature_id>.csv) with every lead of
each fetched cycle; get_nwm downloads only the cycles not already stored.
"""

import io
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pandas as pd
import requests

from hydro.settings import HEADERS, RAW

BASE = "https://storage.googleapis.com/national-water-model"
LEADS = range(1, 241)
COLUMNS = ["cycle_utc", "lead_h", "q_cms"]
WINDOW = 2_500_000  # bytes requested from the chunk offset; chunks are ~1.65-1.75 MB
# All leads of a cycle land in the archive ~6 h 15 min - 6 h 30 min after the cycle time (object
# timestamps, Oct 2023 and Oct-Nov 2025); a forecast made at time t can use cycles <= t - LATENCY_H.
LATENCY_H = 6.5

_SESSION = requests.Session()
_SESSION.headers.update(HEADERS)
_SESSION.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32))
_LAYOUT = {}  # cached from the first file header: offset, n, dtype, scale, fill, index per feature


def get_nwm(feature_id, cycles, raw_dir=RAW / "nwm", threads=16):
    """Medium-range member-1 forecasts for one reach, for the given forecast cycles.

    Inputs:  feature_id (NWM reach ID), cycles (naive UTC timestamps at 00/06/12/18 h)
    Outputs: DataFrame [cycle_utc, lead_h, valid_utc, q_cms] for those cycles (all 240 leads).
             Cycles missing from the archive are skipped with a message.
    """
    path = raw_dir / f"medium_range_mem1_{feature_id}.csv"
    stored = load_raw(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    cycles = pd.DatetimeIndex(cycles)
    missing = cycles.difference(pd.DatetimeIndex(stored["cycle_utc"].unique()))
    if len(missing):
        t0 = time.time()
        new = [fetch_cycle(feature_id, c, threads) for c in missing]
        new = [n for n in new if not n.empty]
        if new:
            stored = pd.concat([d for d in (stored, *new) if not d.empty])
            stored["cycle_utc"] = pd.to_datetime(stored["cycle_utc"])
            stored = stored.drop_duplicates(["cycle_utc", "lead_h"]).sort_values(["cycle_utc", "lead_h"])
            raw_dir.mkdir(parents=True, exist_ok=True)
            stored.to_csv(path, index=False)
        print(f"\tNWM {feature_id}: fetched {len(new)} of {len(missing)} cycles in {time.time() - t0:.0f} s", flush=True)

    out = stored[stored["cycle_utc"].isin(cycles)].copy()
    out["valid_utc"] = out["cycle_utc"] + pd.to_timedelta(out["lead_h"], unit="h")
    return out.reset_index(drop=True)


def fetch_cycle(feature_id, cycle, threads=16):
    """All 240 leads of one cycle for one reach. Empty DataFrame if the cycle is not in the archive."""
    urls = [file_url(cycle, lead) for lead in LEADS]
    try:
        _ensure_layout(urls[0], feature_id)
    except requests.HTTPError as e:
        print(f"\tNWM cycle {cycle:%Y-%m-%d %HZ} unavailable ({e.response.status_code})", flush=True)
        return pd.DataFrame(columns=COLUMNS)
    with ThreadPoolExecutor(threads) as ex:
        q = list(ex.map(lambda u: read_reach(u, feature_id), urls))
    return pd.DataFrame({"cycle_utc": cycle, "lead_h": list(LEADS), "q_cms": q})


def file_url(cycle, lead):
    return (f"{BASE}/nwm.{cycle:%Y%m%d}/medium_range_mem1/"
            f"nwm.t{cycle:%H}z.medium_range.channel_rt_1.f{lead:03d}.conus.nc")


def read_reach(url, feature_id):
    """Streamflow (m³/s) for one reach from one file: one range request for the streamflow chunk."""
    lay = _LAYOUT
    r = _get(url, lay["offset"], lay["offset"] + WINDOW - 1)
    values = _decode(r, lay)
    if values is None:  # chunk not where expected: locate it from this file's own header
        lay = _parse_header(url, feature_id)
        values = _decode(_get(url, lay["offset"], lay["offset"] + lay["size"] - 1), lay)
    v = values[lay["index"][feature_id]]
    return np.nan if v == lay["fill"] else float(v) * lay["scale"]


def load_raw(path):
    """Read a stored reach file."""
    df = pd.read_csv(path)
    df["cycle_utc"] = pd.to_datetime(df["cycle_utc"])
    return df


def _decode(content, lay):
    """Inflate one gzip+shuffle chunk; None if it is incomplete or the wrong length."""
    d = zlib.decompressobj()
    try:
        raw = d.decompress(content)
    except zlib.error:
        return None
    width = lay["dtype"].itemsize
    if not d.eof or len(raw) != width * lay["n"]:
        return None
    # undo HDF5 byte-shuffle: bytes are stored as `width` planes of n bytes each
    return np.frombuffer(raw, np.uint8).reshape(width, lay["n"]).T.copy().view(lay["dtype"]).ravel()


def _ensure_layout(url, feature_id):
    if not _LAYOUT or feature_id not in _LAYOUT["index"]:
        _LAYOUT.update(_parse_header(url, feature_id))


def _parse_header(url, feature_id):
    """Read the file header over range requests: streamflow chunk location, size, dtype, scaling,
    and the array position of the reach."""
    head = _SESSION.head(url, timeout=30)
    head.raise_for_status()
    size = int(head.headers["Content-Length"])
    with h5py.File(io.BufferedReader(_RangeFile(url, size), buffer_size=64 * 1024), "r") as f:
        sf = f["streamflow"]
        if sf.id.get_num_chunks() != 1:
            raise RuntimeError(f"unexpected streamflow chunking in {url}")
        info = sf.id.get_chunk_info(0)
        fids = f["feature_id"][:]
        hits = np.nonzero(fids == feature_id)[0]
        if not len(hits):
            raise ValueError(f"feature_id {feature_id} not in {url}")
        return {"offset": info.byte_offset, "size": info.size, "n": sf.shape[0], "dtype": sf.dtype,
                "scale": float(np.ravel(sf.attrs["scale_factor"])[0]), "fill": int(np.ravel(sf.attrs["_FillValue"])[0]),
                "index": {**_LAYOUT.get("index", {}), feature_id: int(hits[0])}}


def _get(url, start, end, retries=4):
    for attempt in range(retries):
        try:
            r = _SESSION.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 * 2 ** attempt)


class _RangeFile(io.RawIOBase):
    """Read-only file object over HTTP range requests (64 KB blocks, cached), for h5py header parsing."""

    def __init__(self, url, size, block=64 * 1024):
        self.url, self.size, self.block, self.pos, self.cache = url, size, block, 0, {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        out, p = bytearray(), self.pos
        while len(out) < n:
            i = p // self.block
            if i not in self.cache:
                s = i * self.block
                self.cache[i] = _get(self.url, s, min(s + self.block, self.size) - 1)
            blk = self.cache[i][p - i * self.block:]
            take = blk[: n - len(out)]
            out += take
            p += len(take)
        b[:n] = out
        self.pos += n
        return n
