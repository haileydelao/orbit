"""
balances.py -- Mass and energy balances for the reservoir (transient control volume).

    Mass:    dm/dt = mdot_in(t) - mdot_out      (mdot_in drops while the line valve is blocked)
    Energy:  dU/dt = mdot_in*h2 - mdot_out*h(T) - hA*(T - T_amb)     (rigid: no boundary work)
    State:   U = m cv T,   P = m R T / V

Also: time-integrated energy accounting and the minimum (reversible isothermal)
charging work used as the efficiency benchmark.
"""

import numpy as np
from steady_flow import compressor


def reservoir_TP(m, U, p):
    """Temperature [K] and pressure [Pa] from mass and internal energy."""
    T = U / (m * p.gas.cv)
    return T, m * p.gas.R * T / p.V


def supply_state(P_res: float, p):
    """Gas delivered by the compressor: (T2 discharge [K], w_c [J/kg])."""
    if p.fixed_T_in is not None:          # validation hook: bypass the compressor
        return p.fixed_T_in, 0.0
    return compressor(p.P_amb, p.T_amb, P_res, p.eta_c, p.gas)


def inlet_flow(t: float, p, side: int = 0) -> float:
    """Compressor flow reaching the reservoir [kg/s], reduced while the line valve is blocked.

    A blocked valve passes (1 - fault_frac) of the flow between fault_start and fault_end.
    side = -1 / +1 evaluates just before / just after a breakpoint (fault_start or fault_end).
    """
    if p.fault_start is None:
        return p.mdot_in
    tt = t + side * 1e-12
    blocked = p.fault_start <= tt < p.fault_end
    return p.mdot_in * (1.0 - p.fault_frac) if blocked else p.mdot_in


def outlet_flow(P_res: float, p) -> float:
    """Actuator draw [kg/s]: full demand above cabin pressure, ramping to zero over the last 0.2 bar."""
    ramp = (P_res - p.P_amb) / 0.2e5
    return p.mdot_out * min(1.0, max(0.0, ramp))


def rhs(t, y, p):
    """Right-hand side of the mass and energy balances, y = [m, U]."""
    m, U = y
    T, P = reservoir_TP(m, U, p)
    T2, _ = supply_state(P, p)
    mi = inlet_flow(t, p)
    mo = outlet_flow(P, p)
    dm = mi - mo
    dU = mi * p.gas.h(T2) - mo * p.gas.h(T) - p.hA * (T - p.T_amb)
    return [dm, dU]


def totals(r: dict) -> dict:
    """Time-integrated energies [J] and masses [kg] (trapezoid rule on the saved histories;
    breakpoints are stored twice, so jumps in the flow rates integrate exactly)."""
    t = r["t"]
    I = lambda y: float(np.trapezoid(y, t))
    p = r["params"]
    return {
        "W_comp": I(r["W_comp_dot"]), "Q_loss": I(r["Q_loss_dot"]),
        "H_in": I(r["H_in_dot"]), "H_out": I(r["H_out_dot"]),
        "M_in": I(r["mdot_in"]), "M_out": I(r["mdot_out"]),
        "dU": float(r["U"][-1] - r["U0"]), "dm": float(r["m"][-1] - r["m0"]),
    }


def min_isothermal_work(r: dict) -> float:
    """Minimum (reversible, isothermal at T_amb) work to charge the reservoir [J].

        W_min = R T_amb [ m_f ln(m_f/m0) - (m_f - m0) ],  m0 = mass at cabin conditions
    Benchmark for the isothermal charging efficiency  eta_iso = W_min / W_comp.
    """
    p = r["params"]
    m0 = p.P_amb * p.V / (p.gas.R * p.T_amb)
    mf = float(r["m"][-1])
    if mf <= m0:
        return 0.0
    return p.gas.R * p.T_amb * (mf * np.log(mf / m0) - (mf - m0))
