"""Load a plant's YAML config and derive model units.

The YAML holds sourced values in source units (ft, AF, cfs, MW). The rest of the code works in:

    flow      cfs
    storage   cfs·h, measured from the bottom of the operating band (v = 0 at band_ft[0])
    energy    MWh = eta [MWh/cfs·h] × flow [cfs] × 1 h
"""

import yaml

CFS_H_PER_AF = 43560 / 3600  # 1 acre-foot = 43,560 ft³; 1 cfs·h = 3,600 ft³


def load_plant(path, storage_scale=1.0):
    """Read a plant YAML file and add a "model" section in model units.

    storage_scale multiplies the pond volume per foot (same elevation band).
    """
    with open(path) as f:
        plant = yaml.safe_load(f)

    lo_ft, hi_ft = plant["reservoir"]["band_ft"]
    cfs_h_per_ft = plant["reservoir"]["storage_af_per_ft"] * storage_scale * CFS_H_PER_AF
    v_max = (hi_ft - lo_ft) * cfs_h_per_ft

    plant["model"] = {
        "storage_scale": storage_scale,
        "cfs_h_per_ft": cfs_h_per_ft,
        "v_min": 0.0,
        "v_max": v_max,
        "v_start": v_max / 2,  # every case starts with the pond at the middle of the band
        "q_max": float(plant["station"]["q_max_cfs"]),
        "f_min": float(plant["flows"]["min_flow_cfs"]),
        "f_ramp": float(plant["flows"]["ramp_cfs_per_h"]),
        "eta": plant["station"]["capacity_mw"] / plant["station"]["q_max_cfs"],  # constant head
    }
    return plant
