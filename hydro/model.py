"""One planning window of the hydro dispatch model (Pyomo).

    max   Σ_t λ_t η q_t + μ v_H + ψ Σ_d z_d              energy revenue + value of water left + value of releases made
    s.t.  v_t = v_{t-1} + Î_t − q_t − s_t       ∀t      (1) water balance (cfs·h, 1-h steps)
          v_min ≤ v_t ≤ v_max                   ∀t      (2) licensed pond range
          0 ≤ q_t ≤ q_max                       ∀t      (3) turbine capacity
          q_t + s_t ≥ min(F_min, Î_t)           ∀t      (4) minimum flow (or inflow, if less)
          |q_t − q_{t-1}| ≤ F_ramp              ∀t      (5) ramping of turbine flow (spill exempt)
          q_t + s_t ≥ F_rec z_d                 d ∈ D, t ∈ T_d^rec   (6) recreational release
          Σ_{d ∈ D_p} z_d ≤ N_p                 ∀p      (7) no more releases than period p still owes
          Σ_{d ∈ D_p} z_d ≥ N_p − M_p           ∀p      (8) nor fewer than its M_p days after the window can hold
          z_d ∈ {0, 1}                          ∀d      fixed where already announced

A release day z_d already announced, or set by a calendar, is a parameter: with none left to choose
(6) is a required flow per hour and the model is an LP; with some it is a MILP, one binary per
release day still open. D_p are the window's release days in period p, the weeks its releases are
owed over. ψ stands for the later release that one made now spares, in a period that runs past
the window. Where the window holds the whole period, (7) and (8) fix the count and ψ is zero.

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


def solve_window(plant, lmp, inflow, v0, mu, release_flow=None, prev_q=None, solver="highs", announced=None, owed=(),
                 psi=None):
    """Solve one planning window of H hours.

    lmp           price per hour ($/MWh)
    inflow        forecast inflow per hour (cfs)
    v0            storage at the start (cfs·h)
    mu            value of water left at the end ($/cfs·h)
    release_flow  flow a release holds, per hour (cfs; 0 where none)
    prev_q        turbine flow in the hour before the window (cfs); None for no ramp link
    solver        a key of SOLVERS
    announced     z_d, 1 or 0, by release day already decided (day 0 is the first 24 hours). A
                  release day left out is still to choose; None announces a release on every one
    owed          (D_p, N_p, M_p) for each period with a day to choose
    psi           ψ by release day ($ per release); zero where left out

    Outputs: dict with q, s (cfs) and v (end-of-hour storage, cfs·h) per hour; z (release or not,
             by day with a release flow); obj ($); balance_dual (dual of the water balance,
             $/cfs·h per hour; NaN in a MILP); and solve_time (s)
    """
    lmp, inflow = np.asarray(lmp, float), np.asarray(inflow, float)
    H = len(lmp)
    release = np.zeros(H) if release_flow is None else np.asarray(release_flow, float)

    # Sets
    T = range(H)
    ramp_hours = [t for t in T if t > 0 or prev_q is not None]
    D = sorted({t // 24 for t in T if release[t] > 0})                         # release days of the window
    T_rec = {d: [t for t in T if t // 24 == d and release[t] > 0] for d in D}  # release hours of day d
    P = range(len(owed))                                                       # periods with a release day to choose
    if announced is None:
        announced = dict.fromkeys(D, 1)

    # Parameters
    p = plant["model"]
    v_min, v_max = p["v_min"], p["v_max"]    # pond range (cfs·h)
    q_max = p["q_max"]                       # turbine capacity (cfs)
    f_min, f_ramp = p["f_min"], p["f_ramp"]  # minimum flow (cfs), turbine ramp limit (cfs per hour)
    eta = p["eta"]                           # energy per unit of water (MWh/cfs·h)
    D_p = [days for days, _, _ in owed]      # release days of period p in the window
    N = [n for _, n, _ in owed]              # releases period p still owes
    M = [after for _, _, after in owed]      # release days of period p after the window
    psi = {d: (psi or {}).get(d, 0.0) for d in D}  # value of a release made on day d ($)

    # Create model
    m = pyo.ConcreteModel()
    choosing = any(d not in announced for d in D)
    if not choosing:  # an LP: a MILP has no duals
        m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    opt = pyo.SolverFactory(SOLVERS[solver])

    # Variables, with (2) pond range and (3) turbine capacity as bounds
    m.q = pyo.Var(T, bounds=(0, q_max))            # turbine flow (cfs)
    m.s = pyo.Var(T, domain=pyo.NonNegativeReals)  # spill (cfs)
    m.v = pyo.Var(T, bounds=(v_min, v_max))        # storage at the end of hour t (cfs·h)
    m.z = pyo.Var(D, domain=pyo.Binary if choosing else pyo.UnitInterval)  # 1 if day d has a release

    # A release day already announced is no longer a decision. With none left to choose z is
    # declared continuous, so the solver sees an LP and returns duals
    for d in D:
        if d in announced:
            m.z[d].fix(announced[d])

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

    # (6) Recreational release in its hours, on a release day
    m.release = pyo.Constraint([(d, t) for d in D for t in T_rec[d]], rule=lambda m, d, t: m.q[t] + m.s[t] >= release[t] * m.z[d])

    # (7) No more releases than a period still owes
    m.owed_most = pyo.Constraint(P, rule=lambda m, p: sum(m.z[d] for d in D_p[p]) <= N[p])

    # (8) Nor fewer than its release days after the window can hold
    m.owed_least = pyo.Constraint(P, rule=lambda m, p: sum(m.z[d] for d in D_p[p]) >= N[p] - M[p])

    # Objective: energy revenue + value of water left at the end of the window + value of releases made
    m.obj = pyo.Objective(expr=sum(lmp[t] * eta * m.q[t] for t in T) + mu * m.v[H - 1] + sum(psi[d] * m.z[d] for d in D),
                          sense=pyo.maximize)

    # Solve and time model
    tstart = time.time()
    try:
        res = opt.solve(m)
    except NoFeasibleSolutionError as e:
        raise InfeasibleWindow("no feasible schedule for this window") from e
    tend = time.time()
    status = str(res.solver.termination_condition)
    if "infeasible" in status.lower():
        raise InfeasibleWindow(f"window {status}")
    if status != "optimal":
        raise RuntimeError(f"window not optimal: {status}")

    return {
        "q": np.array([pyo.value(m.q[t]) for t in T]),
        "s": np.array([pyo.value(m.s[t]) for t in T]),
        "v": np.array([pyo.value(m.v[t]) for t in T]),
        "z": {d: round(pyo.value(m.z[d])) for d in D},
        "obj": pyo.value(m.obj),
        "balance_dual": np.array([m.dual.get(m.balance[t], np.nan) if hasattr(m, "dual") else np.nan for t in T]),
        "solve_time": tend - tstart,
    }
