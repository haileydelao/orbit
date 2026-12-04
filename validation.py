"""
validation.py -- Physical and numerical consistency checks.

Run directly for a validation report:   python validation.py

Checks
    1. Analytical solution: adiabatic filling at constant inlet temperature.
    2. Tank mass balance:      dm = M_in - M_out
    3. Tank energy balance:    dU = H_in - H_out - Q_loss
    4. Whole-system energy balance (compressor + tank):
           dU = W_comp - Q_loss + M_in*h_amb - H_out
       This checks that the SSSF compressor and the transient tank are coupled correctly.
    5. Solver-tolerance independence.
    6. Ideal-gas consistency: P V = m R T at every saved time.

Balances 2-4 integrate the saved histories with the trapezoid rule, independently
of the ODE solver, so they test that the computed trajectory obeys conservation.
"""

import numpy as np
from transient import TankParams, run_simulation, totals


def analytic_adiabatic_fill_T(m, p: TankParams):
    """Exact T(m) for hA = 0, no outlet, constant inlet temperature T_in.

    U = U0 + h_in (m - m0)  =>  T = (m0 cv T0 + cp T_in (m - m0)) / (m cv)
    As m0 -> 0 (evacuated tank) this gives the textbook result T = k T_in.
    """
    g = p.gas
    m0 = p.P_init * p.V / (g.R * p.T_init)
    return (m0 * g.cv * p.T_init + g.cp * p.fixed_T_in * (m - m0)) / (m * g.cv)


def conservation_check(r: dict) -> dict:
    p, tot = r["params"], totals(r)
    h_amb = p.gas.h(p.T_amb)
    scale_E = max(tot["H_in"], 1.0)
    scale_m = max(tot["M_in"], 1e-12)
    mass = tot["dm"] - (tot["M_in"] - tot["M_out"])
    tank_E = tot["dU"] - (tot["H_in"] - tot["H_out"] - tot["Q_loss"])
    sys_E = tot["dU"] - (tot["W_comp"] - tot["Q_loss"] + tot["M_in"] * h_amb - tot["H_out"])
    ideal_gas = np.max(np.abs(r["P"] * p.V - r["m"] * p.gas.R * r["T"]) / (r["P"] * p.V))
    return {
        "mass_rel_error": abs(mass) / scale_m,
        "tank_energy_rel_error": abs(tank_E) / scale_E,
        "system_energy_rel_error": abs(sys_E) / scale_E,
        "ideal_gas_rel_error": float(ideal_gas),
    }


def tolerance_check(p: TankParams) -> dict:
    """Run at three tolerances; report the spread in final T, P, and run time."""
    out = {}
    for rtol in (1e-4, 1e-6, 1e-8):
        r = run_simulation(p, rtol=rtol, atol=rtol)
        out[rtol] = (r["t"][-1], r["T"][-1], r["P"][-1])
    ref = out[1e-8]
    return {rtol: tuple(abs(a - b) / abs(b) for a, b in zip(v, ref)) for rtol, v in out.items()}


def report():
    print("=" * 64)
    print("VALIDATION REPORT -- ORBIT compressor + reservoir")
    print("=" * 64)

    pv = TankParams(P_init=100.0, T_init=300.0, fixed_T_in=300.0, hA=0.0, P_max=5e5)
    rv = run_simulation(pv)
    err = np.max(np.abs(rv["T"] - analytic_adiabatic_fill_T(rv["m"], pv)))
    print("\n1. Adiabatic fill of a near-vacuum tank vs. analytical solution")
    print(f"   max |T_sim - T_exact| = {err:.2e} K")
    print(f"   final T = {rv['T'][-1]:.2f} K   (limit k*T_in = {pv.gas.k * 300:.2f} K)")

    cases = {
        "baseline (hA = 5 W/K)": TankParams(),
        "cooled tank hA = 30 W/K, outlet 0.005 kg/s": TankParams(hA=30.0, mdot_out=0.005),
        "valve 70 % blocked from 30 s to 80 s": TankParams(hA=20.0, mdot_out=0.004, fault_start=30.0, fault_end=80.0, fault_frac=0.7),
    }
    for name, p in cases.items():
        c = conservation_check(run_simulation(p))
        print(f"\n2-4, 6. Conservation -- {name}")
        for k, v in c.items():
            print(f"   {k:26s} = {v:.2e}")

    print("\n5. Solver tolerance (relative change vs rtol = 1e-8: run time, final T, final P)")
    for rtol, d in tolerance_check(TankParams(hA=20.0)).items():
        print(f"   rtol = {rtol:.0e}:  " + "  ".join(f"{x:.1e}" for x in d))


if __name__ == "__main__":
    report()
