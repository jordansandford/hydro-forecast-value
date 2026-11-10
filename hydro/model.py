"""One planning window of the hydro dispatch LP (Pyomo).

    max   Σ_t λ_t η q_t + μ v_H                          energy revenue + value of water left
    s.t.  v_t = v_{t-1} + I_t − q_t − s_t       ∀t      (1) water balance (cfs·h, 1-h steps)
          v_min ≤ v_t ≤ v_max                   ∀t      (2) licensed pond range
          0 ≤ q_t ≤ q_max                       ∀t      (3) turbine capacity
          q_t + s_t ≥ min(F_min, I_t)           ∀t      (4) minimum flow (or inflow, if less)
          |(q_t + s_t) − (q_{t-1} + s_{t-1})| ≤ F_ramp  (5) ramping of flow below the dam
          q_t + s_t ≥ F_rec z_d                 t ∈ T_d^rec   (6) recreational release

Recreational release days z_d are fixed (calendar) for the toy, so (6) enters as a required
flow per hour (rec_flow), constraint (7) Σ z_d ≤ N_0 is satisfied by the calendar, and the
ψ Σ z_d objective term is a constant and omitted. The model is then an LP.
"""

import time

import numpy as np
import pyomo.environ as pyo

SOLVERS = {"highs": "highs", "gurobi": "gurobi_direct"}


def solve_window(plant, lmp, inflow, v0, mu, rec_flow=None, prev_outflow=None, solver="highs"):
    """Solve one planning window.

    Inputs:
        plant         plant dict from hydro.plant.load_plant (uses plant["model"])
        lmp           day-ahead LMP per hour ($/MWh), length H
        inflow        forecast inflow per hour (cfs), length H
        v0            storage at the start of the window (cfs·h above the band bottom)
        mu            value of water left at the end ($/cfs·h)
        rec_flow      required release flow per hour (cfs; 0 where none), length H
        prev_outflow  outflow in the hour before the window (cfs), for the first ramp constraint
    Outputs: dict with
        q, s, v       turbine flow, spill (cfs) and end-of-hour storage (cfs·h), arrays of length H
        obj           objective value ($)
        water_value   dual of the water balance per hour ($/cfs·h)
        status, build_time, solve_time, total_time (s)
    """
    t_start = time.time()
    p = plant["model"]
    lmp, inflow = np.asarray(lmp, float), np.asarray(inflow, float)
    H = len(lmp)
    rec = np.zeros(H) if rec_flow is None else np.asarray(rec_flow, float)
    T = range(H)

    m = pyo.ConcreteModel()
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)

    # Variables
    m.q = pyo.Var(T)  # turbine flow (cfs)
    m.s = pyo.Var(T)  # spill (cfs)
    m.v = pyo.Var(T)  # storage at the end of hour t (cfs·h)

    # (1) Water balance
    def balance(m, t):
        v_prev = v0 if t == 0 else m.v[t - 1]
        return m.v[t] == v_prev + inflow[t] - m.q[t] - m.s[t]
    m.balance = pyo.Constraint(T, rule=balance)

    # (2) Pond range; (3) turbine capacity; spill is non-negative
    m.v_min = pyo.Constraint(T, rule=lambda m, t: m.v[t] >= p["v_min"])
    m.v_max = pyo.Constraint(T, rule=lambda m, t: m.v[t] <= p["v_max"])
    m.q_min = pyo.Constraint(T, rule=lambda m, t: m.q[t] >= 0)
    m.q_max = pyo.Constraint(T, rule=lambda m, t: m.q[t] <= p["q_max"])
    m.s_min = pyo.Constraint(T, rule=lambda m, t: m.s[t] >= 0)

    # (4) Minimum flow below the dam, or inflow if less
    m.min_flow = pyo.Constraint(T, rule=lambda m, t: m.q[t] + m.s[t] >= min(p["f_min"], inflow[t]))

    # (5) Ramping, both directions
    def outflow_prev(m, t):
        return prev_outflow if t == 0 else m.q[t - 1] + m.s[t - 1]
    ramp_hours = [t for t in T if t > 0 or prev_outflow is not None]
    m.ramp_up = pyo.Constraint(ramp_hours, rule=lambda m, t: m.q[t] + m.s[t] - outflow_prev(m, t) <= p["f_ramp"])
    m.ramp_down = pyo.Constraint(ramp_hours, rule=lambda m, t: outflow_prev(m, t) - m.q[t] - m.s[t] <= p["f_ramp"])

    # (6) Recreational release (days fixed by the calendar)
    rec_hours = [t for t in T if rec[t] > 0]
    m.release = pyo.Constraint(rec_hours, rule=lambda m, t: m.q[t] + m.s[t] >= rec[t])

    # Objective: energy revenue + value of water left at the end of the window
    m.obj = pyo.Objective(expr=sum(lmp[t] * p["eta"] * m.q[t] for t in T) + mu * m.v[H - 1], sense=pyo.maximize)

    build_time = time.time() - t_start
    t_solve = time.time()
    res = pyo.SolverFactory(SOLVERS[solver]).solve(m)
    solve_time = time.time() - t_solve
    status = str(res.solver.termination_condition)
    if status != "optimal":
        raise RuntimeError(f"window LP not optimal: {status}")

    return {
        "q": np.array([pyo.value(m.q[t]) for t in T]),
        "s": np.array([pyo.value(m.s[t]) for t in T]),
        "v": np.array([pyo.value(m.v[t]) for t in T]),
        "obj": pyo.value(m.obj),
        "water_value": np.array([m.dual.get(m.balance[t], np.nan) for t in T]),
        "status": status,
        "build_time": build_time,
        "solve_time": solve_time,
        "total_time": time.time() - t_start,
    }
