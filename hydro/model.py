"""One planning window of the hydro dispatch LP (Pyomo).

    max   Σ_t λ_t η q_t + μ v_H                          energy revenue + value of water left
    s.t.  v_t = v_{t-1} + I_t − q_t − s_t       ∀t      (1) water balance (cfs·h, 1-h steps)
          v_min ≤ v_t ≤ v_max                   ∀t      (2) licensed pond range
          0 ≤ q_t ≤ q_max                       ∀t      (3) turbine capacity
          q_t + s_t ≥ min(F_min, I_t)           ∀t      (4) minimum flow (or inflow, if less)
          |q_t − q_{t-1}| ≤ F_ramp              ∀t      (5) ramping of turbine flow (spill exempt)
          q_t + s_t ≥ F_rec z_d                 t ∈ T_d^rec   (6) recreational release

Release days z_d are fixed by a calendar, so (6) is a required flow per hour and the model is an LP.

The ramp limit (5) applies to turbine flow, not spill: when the pond is full and inflow rises
faster than the turbines may ramp, the excess spills (licenses suspend ramp limits in high water).
The turbine flow inherited from the hour before the window can make it infeasible; solve_window
then raises InfeasibleWindow and the caller decides which rule gives way.
"""

import time

import numpy as np
import pyomo.environ as pyo
from pyomo.contrib.solver.common.util import NoFeasibleSolutionError

SOLVERS = {"highs": "highs", "gurobi": "gurobi_direct"}


class InfeasibleWindow(Exception):
    """No schedule satisfies every constraint of the window."""


def solve_window(plant, lmp, inflow, v0, mu, release_flow=None, prev_q=None, solver="highs"):
    """Solve one planning window of H hours.

    Per hour: lmp ($/MWh), forecast inflow (cfs), release_flow (required release, cfs; 0 where none).
    v0 is the storage at the start (cfs·h), mu the value of water left at the end ($/cfs·h) and
    prev_q the turbine flow in the hour before the window (cfs; None for no ramp link).

    Outputs: dict with q, s (cfs) and v (end-of-hour storage, cfs·h) per hour, obj ($),
             balance_dual (dual of the water balance, $/cfs·h per hour) and solve_time (s)
    """
    lmp, inflow = np.asarray(lmp, float), np.asarray(inflow, float)
    H = len(lmp)
    release = np.zeros(H) if release_flow is None else np.asarray(release_flow, float)

    # Sets
    T = range(H)
    ramp_hours = [t for t in T if t > 0 or prev_q is not None]
    release_hours = [t for t in T if release[t] > 0]

    # Parameters
    p = plant["model"]
    v_min, v_max = p["v_min"], p["v_max"]    # pond range (cfs·h)
    q_max = p["q_max"]                       # turbine capacity (cfs)
    f_min, f_ramp = p["f_min"], p["f_ramp"]  # minimum flow (cfs), turbine ramp limit (cfs per hour)
    eta = p["eta"]                           # energy per unit of water (MWh/cfs·h)

    # Create model
    m = pyo.ConcreteModel()
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    opt = pyo.SolverFactory(SOLVERS[solver])

    # Variables, with (2) pond range and (3) turbine capacity as bounds
    m.q = pyo.Var(T, bounds=(0, q_max))            # turbine flow (cfs)
    m.s = pyo.Var(T, domain=pyo.NonNegativeReals)  # spill (cfs)
    m.v = pyo.Var(T, bounds=(v_min, v_max))        # storage at the end of hour t (cfs·h)

    # (1) Water balance
    def balance(m, t):
        v_before = v0 if t == 0 else m.v[t - 1]
        return m.v[t] == v_before + inflow[t] - m.q[t] - m.s[t]
    m.balance = pyo.Constraint(T, rule=balance)

    # (4) Minimum flow below the dam, or inflow if less
    m.min_flow = pyo.Constraint(T, rule=lambda m, t: m.q[t] + m.s[t] >= min(f_min, inflow[t]))

    # (5) Ramping of turbine flow, both directions (spill exempt)
    def q_before(m, t):
        return prev_q if t == 0 else m.q[t - 1]
    m.ramp_up = pyo.Constraint(ramp_hours, rule=lambda m, t: m.q[t] - q_before(m, t) <= f_ramp)
    m.ramp_dn = pyo.Constraint(ramp_hours, rule=lambda m, t: m.q[t] - q_before(m, t) >= -f_ramp)

    # (6) Recreational release on its calendar hours
    m.release = pyo.Constraint(release_hours, rule=lambda m, t: m.q[t] + m.s[t] >= release[t])

    # Objective: energy revenue + value of water left at the end of the window
    m.obj = pyo.Objective(expr=sum(lmp[t] * eta * m.q[t] for t in T) + mu * m.v[H - 1], sense=pyo.maximize)

    # Solve and time model
    tstart = time.time()
    try:
        res = opt.solve(m)
    except NoFeasibleSolutionError as e:
        raise InfeasibleWindow("no feasible schedule for this window") from e
    tend = time.time()
    status = str(res.solver.termination_condition)
    if "infeasible" in status.lower():
        raise InfeasibleWindow(f"window LP {status}")
    if status != "optimal":
        raise RuntimeError(f"window LP not optimal: {status}")

    return {
        "q": np.array([pyo.value(m.q[t]) for t in T]),
        "s": np.array([pyo.value(m.s[t]) for t in T]),
        "v": np.array([pyo.value(m.v[t]) for t in T]),
        "obj": pyo.value(m.obj),
        "balance_dual": np.array([m.dual.get(m.balance[t], np.nan) for t in T]),
        "solve_time": tend - tstart,
    }
