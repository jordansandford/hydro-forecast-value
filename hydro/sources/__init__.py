"""Data sources: one module per provider. All return hourly series on a naive fixed-EST index."""

EST = "Etc/GMT+5"  # fixed UTC-5 all year, no DST (POSIX sign convention is inverted)
HEADERS = {"User-Agent": "mit-15s09-class-project"}
