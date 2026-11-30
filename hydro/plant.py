"""Load a plant's YAML config and derive model units.

The YAML holds sourced values in source units (ft, AF, cfs, MW). Everything the model
needs is derived here, so the rest of the code works in one unit system:

    flow      cfs
    storage   cfs·h, measured from the bottom of the operating band (v = 0 at band_ft[0])
    energy    MWh = eta [MWh/cfs·h] × flow [cfs] × 1 h
"""

from pathlib import Path

import yaml

CFS_H_PER_AF = 43560 / 3600  # 1 acre-foot = 43,560 ft³; 1 cfs·h = 3,600 ft³  ->  12.1 cfs·h/AF


def load_plant(path, storage_scale=1.0):
    """Read a plant YAML file and return it as a dict with a derived "model" section.

    storage_scale multiplies the pond volume per foot (same elevation band).

    Outputs: dict with every YAML key as written, plus plant["model"] holding
             v_min, v_max, v0 (cfs·h), cfs_h_per_ft, q_max, f_min, f_ramp (cfs), eta (MWh/cfs·h)
    """
    with open(Path(path)) as f:
        plant = yaml.safe_load(f)

    res = plant["reservoir"]
    lo_ft, hi_ft = res["band_ft"]
    cfs_h_per_ft = res["storage_af_per_ft"] * storage_scale * CFS_H_PER_AF
    v_max = (hi_ft - lo_ft) * cfs_h_per_ft

    plant["model"] = {
        "storage_scale": storage_scale,
        "cfs_h_per_ft": cfs_h_per_ft,
        "v_min": 0.0,
        "v_max": v_max,
        "v0": _initial_storage(res["v0"], lo_ft, hi_ft, cfs_h_per_ft),
        "q_max": float(plant["plant"]["q_max_cfs"]),
        "f_min": float(plant["flows"]["min_flow_cfs"]),
        "f_ramp": float(plant["flows"]["ramp_cfs_per_h"]),
        "eta": float(plant["plant"]["eta_mwh_per_cfs_h"]),
    }
    return plant


def storage_to_ft(plant, v):
    """Convert storage (cfs·h above the band bottom) to pond elevation (ft). Works on arrays."""
    return plant["reservoir"]["band_ft"][0] + v / plant["model"]["cfs_h_per_ft"]


def ft_to_storage(plant, ft):
    """Convert pond elevation (ft) to storage (cfs·h above the band bottom). Works on arrays."""
    return (ft - plant["reservoir"]["band_ft"][0]) * plant["model"]["cfs_h_per_ft"]


def _initial_storage(v0, lo_ft, hi_ft, cfs_h_per_ft):
    """Initial storage from the YAML "v0" entry: "midpoint" or an elevation in ft."""
    ft = (lo_ft + hi_ft) / 2 if v0 == "midpoint" else float(v0)
    if not lo_ft <= ft <= hi_ft:
        raise ValueError(f"v0 = {ft} ft is outside the band [{lo_ft}, {hi_ft}]")
    return (ft - lo_ft) * cfs_h_per_ft
