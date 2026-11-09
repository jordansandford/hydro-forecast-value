"""Download raw data for one plant into data/raw/.

Usage (from the repo root):
    python -m scripts.fetch_data config/wilder.yaml [--start 2022-12-01] [--end 2026-10-31]

USGS: every site in the config's inflow section, 15-min discharge.
ISO-NE: day-ahead LMP at the config's price node (resumable; ~1,400 daily files).
"""

import argparse
from pathlib import Path

from hydro.config import load_plant
from hydro.sources import isone, usgs

RAW = Path("data/raw")


def plant_sites(plant):
    """All USGS sites a plant config refers to."""
    inflow = plant["inflow"]
    sites = {inflow["regulated"]["site"], inflow["natural"]["site"],
             inflow["validation"]["outflow_site"], inflow["validation"]["subtract_site"]}
    return sorted(sites)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--start", default="2022-12-01")
    ap.add_argument("--end", default="2026-10-31")
    ap.add_argument("--skip-prices", action="store_true")
    args = ap.parse_args()
    plant = load_plant(args.config)

    for site in plant_sites(plant):
        df = usgs.fetch_iv(site, args.start, args.end)
        usgs.save_raw(df, RAW / "usgs" / f"{site}.csv")
        print(f"\tUSGS {site}: {len(df):,} rows, {df['cfs'].isna().mean():.1%} missing", flush=True)

    if not args.skip_prices:
        node = plant["price"]["node_id"]
        isone.fetch_lmp(node, args.start, args.end, "da", RAW / "isone" / f"da_{node}.csv")


if __name__ == "__main__":
    main()
