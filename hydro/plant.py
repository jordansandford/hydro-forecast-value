"""Load a plant's YAML config and derive model units.

The YAML holds sourced values in source units (ft, AF, cfs, MW). The rest of the code works in:

    flow      cfs
    storage   cfs·h, measured from the bottom of the operating band (v = 0 at band_ft[0])
    energy    MWh = eta [MWh/cfs·h] × flow [cfs] × 1 h
"""

import yaml

from hydro.settings import POND_START

CFS_H_PER_AF = 43560 / 3600  # 1 acre-foot = 43,560 ft³; 1 cfs·h = 3,600 ft³


def load_plant(path, storage_days=None, mean_inflow_cfs=None, storm_scale=1.0, spring_storm_scale=1.0):
    """Read a plant YAML file and add a "model" section in model units.

    A day of storage is 24 hours of mean_inflow_cfs. storage_days resizes the pond to that many
    days between the same elevations; None keeps the plant's own volume, measured in days when
    mean_inflow_cfs is given. The storm scales make the storms of the plant's river larger or
    smaller than those observed (hydro.inputs.scale_storms); at 1 it is the observed river.
    """
    with open(path) as f:
        plant = yaml.safe_load(f)

    lo_ft, hi_ft = plant["reservoir"]["band_ft"]
    cfs_h_per_ft = plant["reservoir"]["storage_af_per_ft"] * CFS_H_PER_AF
    if storage_days is not None:
        cfs_h_per_ft = storage_days * 24 * mean_inflow_cfs / (hi_ft - lo_ft)
    v_max = (hi_ft - lo_ft) * cfs_h_per_ft
    if storage_days is None and mean_inflow_cfs is not None:
        storage_days = v_max / (24 * mean_inflow_cfs)

    plant["model"] = {
        "mean_inflow_cfs": mean_inflow_cfs,
        "storage_days": storage_days,
        "storm_scale": storm_scale,
        "spring_storm_scale": spring_storm_scale,
        "cfs_h_per_ft": cfs_h_per_ft,
        "v_min": 0.0,
        "v_max": v_max,
        "v_start": POND_START * v_max,
        "q_max": float(plant["station"]["q_max_cfs"]),
        "f_min": float(plant["flows"]["min_flow_cfs"]),
        "f_ramp": float(plant["flows"]["ramp_cfs_per_h"]),
        "eta": plant["station"]["capacity_mw"] / plant["station"]["q_max_cfs"],  # constant head
    }
    return plant
