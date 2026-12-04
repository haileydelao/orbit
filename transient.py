"""
transient.py -- Transient model: a compressor (SSSF) charging a rigid reservoir (transient CV).

SYSTEM
    Cabin air (1) --> [compressor, SSSF] --(2)--> [reservoir, transient CV] --> actuators
                                                        |
                                                        +--> thermal-control loop (heat out)

ASSUMPTIONS
    1. Ideal gas, constant specific heats (properties.py).
    2. Quasi-steady adiabatic compressor discharging at the instantaneous reservoir pressure.
    3. Negligible kinetic and potential energy changes.
    4. Uniform (well-mixed) reservoir contents: a single P and T.
    5. Rigid reservoir: no boundary work.
    6. Thermal control removes heat as Q = hA (T - T_cabin).
    7. No leaks. Actuators draw mdot_out while the reservoir is above cabin pressure.
    8. The compressor shuts off at P_max (pressure switch) or at m_stop, whichever comes first.

Equations: balances.py.  Numerical method: solver.py.
"""

from dataclasses import dataclass, field, replace
import numpy as np

from properties import IdealGas, AIR
from balances import reservoir_TP, supply_state, inlet_flow, outlet_flow, rhs, totals, min_isothermal_work  # noqa: F401
from solver import integrate, advance, terminal_event


@dataclass
class TankParams:
    # Reservoir
    V: float = 0.5               # reservoir volume [m^3]
    P_init: float = 101_325.0    # initial pressure [Pa]
    T_init: float = 300.0        # initial temperature [K]
    hA: float = 5.0              # thermal-control coefficient x area [W/K] (5 = passive only)
    # Cabin (compressor inlet)
    P_amb: float = 101_325.0     # [Pa]
    T_amb: float = 300.0         # [K]
    # Compressor
    mdot_in: float = 0.02        # mass flow rate [kg/s]
    eta_c: float = 0.80          # isentropic efficiency [-]
    # Actuators
    mdot_out: float = 0.0        # demand [kg/s]
    # Control
    P_max: float = 10e5          # pressure switch [Pa]
    m_stop: float | None = None  # optional shutoff at this reservoir mass [kg]
    t_end: float = 300.0         # maximum run time [s]
    # Line-valve fault: the valve passes only (1 - fault_frac) of the flow between these times
    fault_start: float | None = None  # [s]
    fault_end: float | None = None    # [s]
    fault_frac: float = 1.0           # fraction blocked (1 = fully blocked)
    fixed_T_in: float | None = None   # validation hook: bypass the compressor
    gas: IdealGas = field(default_factory=lambda: AIR)

    def copy(self, **changes) -> "TankParams":
        return replace(self, **changes)


def run_simulation(p: TankParams, rtol: float = 1e-8, atol: float = 1e-8, n_points: int = 2001) -> dict:
    """Solve the transient model and return time histories of every state, flow and power."""
    g = p.gas
    m0 = p.P_init * p.V / (g.R * p.T_init)
    U0 = m0 * g.cv * p.T_init

    events = [terminal_event(lambda t, y: reservoir_TP(y[0], y[1], p)[1] - p.P_max)]
    if p.m_stop is not None:
        events.append(terminal_event(lambda t, y: y[0] - p.m_stop))

    breaks = [] if p.fault_start is None else [p.fault_start, p.fault_end]
    t, (m, U), which, side = integrate(rhs, [m0, U0], p.t_end, args=(p,), events=events,
                                       rtol=rtol, atol=atol, n_points=n_points, breakpoints=breaks)
    stop_reason = {None: "time limit", 0: "pressure switch (P_max)", 1: "mass target reached"}[which]

    T = U / (m * g.cv)
    P = m * g.R * T / p.V
    T2, w_c = np.array([supply_state(Pi, p) for Pi in P]).T
    mdot_out = np.array([outlet_flow(Pi, p) for Pi in P])
    mdot_in = np.array([inlet_flow(ti, p, si) for ti, si in zip(t, side)])
    blocked = mdot_in < p.mdot_in * (1 - 1e-12)

    return {
        "params": p, "t": t, "m": m, "U": U, "T": T, "P": P, "T2": T2, "mdot_out": mdot_out,
        "mdot_in": mdot_in, "blocked": blocked,   # flow reaching the reservoir, valve state
        "W_comp_dot": mdot_in * w_c,            # compressor power [W] (a blocked line unloads the compressor)
        "Q_loss_dot": p.hA * (T - p.T_amb),     # heat to thermal control [W]
        "H_in_dot": mdot_in * g.h(T2),          # enthalpy flow in [W]
        "H_out_dot": mdot_out * g.h(T),         # enthalpy flow out [W]
        "m0": m0, "U0": U0, "stop_reason": stop_reason,
    }


# --------------------------------------------------------------------------
# Live console: advance the system in real time under changing operator controls
# --------------------------------------------------------------------------
def live_step(m: float, U: float, dt: float, p: TankParams):
    """Advance (m, U) by dt with the current controls in p (constant over the step).

    If the compressor is running and the pressure switch trips during the step, the
    compressor stops at that instant and the rest of the step continues with it off.
    Returns (m, U, tripped).
    """
    tripped = False
    if p.mdot_in > 0:
        ev = terminal_event(lambda t, y: reservoir_TP(y[0], y[1], p)[1] - p.P_max)
        y, t_hit, which = advance(rhs, [m, U], dt, args=(p,), events=[ev])
        if which is not None:
            tripped = True
            rest = dt - t_hit
            if rest > 1e-9:
                y, _, _ = advance(rhs, y, rest, args=(p.copy(mdot_in=0.0),))
    else:
        y, _, _ = advance(rhs, [m, U], dt, args=(p,))
    return float(y[0]), float(y[1]), tripped
