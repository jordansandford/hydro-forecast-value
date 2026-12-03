"""NOAA National Water Model (NWM) operational medium-range forecasts at single reaches.

Source: the public NWM archive on Google Cloud (NOAA Open Data Dissemination), from FIRST_DAY:
    https://storage.googleapis.com/national-water-model/nwm.YYYYMMDD/medium_range_mem1/
        nwm.tHHz.medium_range.channel_rt_1.fLLL.conus.nc
Member 1 (forced by GFS), cycles at 00/06/12/18 UTC, ten days of leads, streamflow in m³/s
(instantaneous at the valid time). Before v2.0 there is one run, in medium_range/ as
...channel_rt.fLLL...; before v2.1 a cycle has a file every 3 h, from it every hour. The model
version that made a file is in its header.

Each file holds streamflow for all ~2.7M reaches of the country, compressed in one block or in
three. We fetch only the first block with an HTTP range request, decompress it in memory, keep
the requested reaches and discard the rest; nothing but the extracted values is written to disk.
Where the block sits, and each reach's place in it, are read from the header of a cycle's first
file; a file whose block is not there, or a reach beyond the first block, is read through that
file's own header.

One local table (data/raw/nwm/medium_range_mem1.csv): a row per cycle and reach with the model
version and a column per lead hour, empty where the cycle has no file. A row with no version
marks a cycle the archive does not hold complete.
"""

import io
import re
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pandas as pd
import requests

from hydro.settings import HEADERS, RAW

BASE = "https://storage.googleapis.com/national-water-model"
LISTING = "https://storage.googleapis.com/storage/v1/b/national-water-model/o"
FILE = "medium_range_mem1.csv"
FIRST_DAY = "2018-09-17"
FOLDERS = (("medium_range_mem1", "channel_rt_1"), ("medium_range", "channel_rt"))  # member 1; the one run before v2.0
LEADS_H = 240
MAX_AGE_H = 72  # how much older a cycle may be to stand in for a missing one: the archive's longest hole (2020-03-14 to 16)
# All leads of a cycle land in the archive ~6 h to 6 h 40 min after the cycle time (object timestamps,
# 2018-2026); a forecast made at time t can use cycles <= t - LATENCY_H.
LATENCY_H = 6.5

_SESSION = requests.Session()
_SESSION.headers.update(HEADERS)
_SESSION.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32))
_POSITIONS = {}  # each reach's place in the streamflow array, per (version, reaches, stored size of the reach IDs)


def get_nwm(feature_ids, cycles, raw_dir=RAW / "nwm", threads=16):
    """Make the stored table hold each of `cycles` (naive UTC timestamps at 00/06/12/18 h) for
    each reach. Where the archive lacks a cycle, the newest complete one before it is stored to
    stand in, up to MAX_AGE_H older.

    Cycles are fetched newest first and saved one by one, so an interrupted download resumes.
    """
    cycles = pd.DatetimeIndex(cycles).unique().sort_values(ascending=False)
    if len(cycles) and cycles.min() < pd.Timestamp(FIRST_DAY):
        raise ValueError(f"the NWM archive starts {FIRST_DAY}; asked for {cycles.min()}")
    path = raw_dir / FILE
    in_archive = dict(load_nwm(raw_dir)["version"].notna()) if path.exists() else {}  # by (reach, cycle) stored

    t0, fetched = time.time(), 0
    for cycle in cycles:
        for age_h in range(0, MAX_AGE_H + 1, 6):
            candidate = cycle - pd.Timedelta(hours=age_h)
            known = [in_archive.get((f, candidate)) for f in feature_ids]
            if False in known:
                continue
            wanted = [f for f, k in zip(feature_ids, known) if k is None]
            if not wanted:
                break
            found = fetch_cycle(wanted, candidate, threads)
            version, q = (None, np.full((len(wanted), LEADS_H), np.nan)) if found is None else found
            rows = pd.concat([pd.DataFrame({"feature_id": wanted, "cycle_utc": candidate, "version": version}),
                              pd.DataFrame(q, columns=range(1, LEADS_H + 1))], axis=1)
            raw_dir.mkdir(parents=True, exist_ok=True)
            rows.to_csv(path, mode="a", header=not path.exists(), index=False, date_format="%Y-%m-%d %H:%M")
            in_archive.update({(f, candidate): found is not None for f in wanted})
            if found is None:
                print(f"\tNWM cycle {candidate:%Y-%m-%d %HZ} is not complete in the archive", flush=True)
                continue
            fetched += 1
            if fetched % 25 == 0:
                print(f"\tNWM: {fetched} cycles fetched, at {candidate:%Y-%m-%d %HZ}, "
                      f"{(time.time() - t0) / fetched:.1f} s a cycle", flush=True)
            break
        else:
            print(f"\tno NWM cycle within {MAX_AGE_H} h before {cycle:%Y-%m-%d %HZ}", flush=True)
    if fetched:
        print(f"\tNWM: {fetched} cycles fetched in {time.time() - t0:.0f} s", flush=True)


def load_nwm(raw_dir=RAW / "nwm"):
    """The stored table: streamflow (m³/s) by reach and cycle (naive UTC), a column per lead hour
    (1 to LEADS_H), and the NWM version that made the cycle (empty for a cycle the archive
    lacks)."""
    table = pd.read_csv(raw_dir / FILE, parse_dates=["cycle_utc"]).set_index(["feature_id", "cycle_utc"]).sort_index()
    return table.rename(columns={str(lead): lead for lead in range(1, LEADS_H + 1)})


def fetch_cycle(feature_ids, cycle, threads=16):
    """One cycle's forecast at the reaches.

    Outputs: (NWM version, array [reach, lead − 1] in m³/s, NaN where the cycle has no file), or
             None if the archive does not hold every file of the cycle.
    """
    files = archive_files(cycle)
    leads = sorted(files)
    if len(leads) < 2 or leads != list(range(leads[0], LEADS_H + 1, leads[1] - leads[0])):
        return None
    layout = _layout(files[leads[0]], feature_ids)
    with ThreadPoolExecutor(threads) as pool:
        values = list(pool.map(lambda lead: read_reaches(files[lead], layout, feature_ids), leads))
    q = np.full((len(feature_ids), LEADS_H), np.nan)
    q[:, np.array(leads) - 1] = np.array(values).T
    return layout["version"], q


def archive_files(cycle):
    """URL of each lead file of a cycle that the archive holds whole, by lead hour. A file far
    smaller than the cycle's others is a broken one and is left out."""
    for folder, product in FOLDERS:
        prefix = f"nwm.{cycle:%Y%m%d}/{folder}/nwm.t{cycle:%H}z.medium_range.{product}.f"
        listing = _request(LISTING, params={"prefix": prefix, "fields": "items(name,size)", "maxResults": 1000}).json()
        sizes = {item["name"]: int(item["size"]) for item in listing.get("items", [])}
        if sizes:
            return {int(re.search(r"\.f(\d+)\.", name).group(1)): f"{BASE}/{name}"
                    for name, size in sizes.items() if size > np.median(list(sizes.values())) / 2}
    return {}


def read_reaches(url, layout, feature_ids):
    """Streamflow (m³/s) at the reaches from one file: one range request for the first block of
    the streamflow array, or the file's own header when that does not serve."""
    places = np.array([layout["place"][f] for f in feature_ids])
    block = _first_block(url, layout) if places.max() < layout["block_len"] else None
    if block is None:
        with _open(url) as f:
            block = f["streamflow"][: places.max() + 1]
    values = block[places]
    return np.where(values == layout["fill"], np.nan, np.round(values * layout["scale"], layout["decimals"]))


def _first_block(url, layout):
    """The first block of the streamflow array, inflated; None if it is not where the layout says."""
    inflate = zlib.decompressobj()
    start, size, raw = layout["offset"], int(1.1 * layout["size"]), b""
    try:
        while not inflate.eof and len(raw) <= layout["width"] * layout["block_len"]:
            raw += inflate.decompress(_request(url, headers={"Range": f"bytes={start}-{start + size - 1}"}).content)
            start, size = start + size, max(layout["size"] // 4, 1)
    except zlib.error:
        return None
    if not inflate.eof or len(raw) != layout["width"] * layout["block_len"]:
        return None
    # undo HDF5 byte-shuffle: bytes are stored as `width` planes of block_len bytes each
    return np.frombuffer(raw, np.uint8).reshape(layout["width"], -1).T.copy().view(layout["dtype"]).ravel()


def _layout(url, feature_ids):
    """From one file's header: the NWM version, where the first block of the streamflow array
    sits and how it is stored, and each reach's place in the array."""
    with _open(url) as f:
        sf = f["streamflow"]
        stated = f.attrs["NWM_version_number"] if "NWM_version_number" in f.attrs else f.attrs["model_version"]
        version = "v" + re.search(r"\d+\.\d+", stated.decode() if isinstance(stated, bytes) else str(stated)).group()
        key = (version, sf.shape[0], f["feature_id"].id.get_storage_size())
        place = _POSITIONS.setdefault(key, {})
        if not set(feature_ids) <= set(place):
            ids = f["feature_id"][:]
            for feature_id in feature_ids:
                hits = np.nonzero(ids == feature_id)[0]
                if not len(hits):
                    raise ValueError(f"feature_id {feature_id} not in {url}")
                place[feature_id] = int(hits[0])
        first = sf.id.get_chunk_info(0)
        scale = float(np.ravel(sf.attrs["scale_factor"])[0])
        return {"version": version, "offset": first.byte_offset, "size": first.size, "block_len": min(sf.chunks[0], sf.shape[0]),
                "dtype": sf.dtype, "width": sf.dtype.itemsize, "scale": scale, "decimals": int(round(-np.log10(scale))),
                "fill": int(np.ravel(sf.attrs["_FillValue"])[0]), "place": place}


def _open(url):
    """A file of the archive, read through range requests as it is needed."""
    size = int(_request(url, method="HEAD").headers["Content-Length"])
    return h5py.File(io.BufferedReader(_RangeFile(url, size), buffer_size=64 * 1024), "r")


def _request(url, method="GET", retries=5, **kwargs):
    for attempt in range(retries):
        try:
            r = _SESSION.request(method, url, timeout=60, **kwargs)
            r.raise_for_status()
            return r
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
                self.cache[i] = _request(self.url, headers={"Range": f"bytes={s}-{min(s + self.block, self.size) - 1}"}).content
            blk = self.cache[i][p - i * self.block:]
            take = blk[: n - len(out)]
            out += take
            p += len(take)
        b[:n] = out
        self.pos += n
        return n
