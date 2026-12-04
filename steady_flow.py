"""
steady_flow.py -- Steady-state steady-flow (SSSF) device calculations.

The compressor is evaluated quasi-steadily: at every instant it obeys the SSSF
energy balance  w_in = h2 - h1  (adiabatic, KE and PE changes neglected).
"""

from properties import IdealGas


def compressor(P_in: float, T_in: float, P_out: float, eta_c: float, gas: IdealGas):
    """Adiabatic compressor with isentropic efficiency eta_c.

    T_out_s = T_in * (P_out/P_in)^((k-1)/k)        (isentropic outlet)
    T_out   = T_in + (T_out_s - T_in) / eta_c      (actual outlet)
    w_in    = cp * (T_out - T_in)                  (specific work input, J/kg)

    The pressure ratio is floored at 1: the compressor never produces a pressure drop.
    Returns (T_out [K], w_in [J/kg]).
    """
    ratio = max(P_out / P_in, 1.0)
    T_out_s = T_in * ratio ** ((gas.k - 1.0) / gas.k)
    T_out = T_in + (T_out_s - T_in) / eta_c
    return T_out, gas.cp * (T_out - T_in)
