"""Shared settings: repo paths, time convention, HTTP headers."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"  # downloaded data, fetched automatically when missing
RESULTS = ROOT / "results"

# The record that inputs are built on. ISO-NE's daily price files start 2016-01-01.
RECORD_START, RECORD_END = "2016-01-01", "2026-10-31"

EST = "Etc/GMT+5"  # all times are naive fixed EST (UTC-5) all year, no DST (POSIX sign is inverted)
HEADERS = {"User-Agent": "mit-15s09-class-project"}
