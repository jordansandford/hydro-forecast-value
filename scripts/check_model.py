"""Sense checks on the window LP and the real-time step, on cases small enough to solve by hand.

Usage (from the repo root):
    python -m scripts.check_model
"""

import numpy as np

from hydro.model import solve_window
from hydro.simulate import realize_day


def tiny_plant(**overrides):
    """A 2-hour toy plant: storage 0-10 cfs·h, turbine 5 cfs, η = 1 MWh/cfs·h, no flow limits."""
    model = {"v_min": 0.0, "v_max": 10.0, "q_max": 5.0, "f_min": 0.0, "f_ramp": 1e6, "eta": 1.0}
    model.update(overrides)
    return {"model": model}


def check(name, got, want, tol=1e-6):
    ok = np.allclose(got, want, atol=tol)
    print(f"\t{'PASS' if ok else 'FAIL'}  {name}: got {np.round(got, 4)}, want {want}")
    return ok


def main():
    results = []

    # 1. Arbitrage. 6 units of water, prices 10 then 20, no end value:
    #    run full (5) in the $20 hour and the remaining 1 in the $10 hour -> 1×10 + 5×20 = 110.
    r = solve_window(tiny_plant(), [10, 20], [0, 0], v0=6, mu=0)
    results += [check("arbitrage q", r["q"], [1, 5]), check("arbitrage obj", r["obj"], 110)]

    # 2. End-of-window water value 15 sits between the prices: hold back the $10 hour's water.
    #    q = [0, 5], 1 unit left × 15 -> 100 + 15 = 115.
    r = solve_window(tiny_plant(), [10, 20], [0, 0], v0=6, mu=15)
    results += [check("water value q", r["q"], [0, 5]), check("water value obj", r["obj"], 115)]

    # 3. Pond full and inflow 8/h with turbine 5: the rest must spill (3/h), storage stays full.
    #    (mu > 0 so keeping the water beats spilling it at the end; with mu = 0 that is a tie.)
    r = solve_window(tiny_plant(), [10, 20], [8, 8], v0=10, mu=1)
    results += [check("spill s", r["s"], [3, 3]), check("spill v", r["v"], [10, 10])]

    # 4. Minimum flow 2 with inflow 1: required outflow is min(2, 1) = 1 in each hour,
    #    even at a $0 price. Pond starts empty, so q = [1, 1].
    r = solve_window(tiny_plant(f_min=2), [0, 0], [1, 1], v0=0, mu=0)
    results += [check("min flow q+s", r["q"] + r["s"], [1, 1])]

    # 5. Ramp limit 2 from a previous outflow of 0: outflow can reach at most 2 then 4,
    #    so the $20 hour can't run at full capacity.
    r = solve_window(tiny_plant(f_ramp=2), [10, 20], [0, 0], v0=10, mu=0, prev_outflow=0)
    results += [check("ramp q", r["q"], [2, 4])]

    # 6. Release of 4 required in the cheap first hour: q = [4, 5] would need 9 > 6,
    #    so the release takes 4 and the $20 hour gets the remaining 2.
    r = solve_window(tiny_plant(), [10, 20], [0, 0], v0=6, mu=0, rec_flow=[4, 0])
    results += [check("release q", r["q"], [4, 2])]

    # 7. Water balance holds in every hour of a solve.
    r = solve_window(tiny_plant(), [10, 20], [3, 1], v0=5, mu=12)
    v_prev = np.r_[5, r["v"][:-1]]
    results += [check("balance residual", r["v"] - (v_prev + np.array([3, 1]) - r["q"] - r["s"]), [0, 0])]

    # 8. Real-time step, too full: plan q = 0, pond at 9, actual inflow 4/h.
    #    Hour 1 would reach 13 -> run 3 through turbines; hour 2 inflow 4 -> 4 through turbines.
    a = realize_day(tiny_plant(), [0, 0], [0, 0], [4, 4], v0=9)
    results += [check("realize full q", a["q"], [3, 4]), check("realize full v", a["v"], [10, 10])]

    # 9. Real-time step, too empty: plan q = 5, pond at 3, actual inflow 0, f_min 0.
    #    Hour 1 can only release 3; hour 2 releases 0.
    a = realize_day(tiny_plant(), [5, 5], [0, 0], [0, 0], v0=3)
    results += [check("realize empty q", a["q"], [3, 0]), check("realize empty v", a["v"], [0, 0])]

    print(f"\n\t{sum(results)}/{len(results)} checks passed")
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
