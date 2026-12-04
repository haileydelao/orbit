"""
investigations.py -- Parameter studies for the report (deliverables 5-7).

Run:  python investigations.py
Saves one figure per study to ./figures/ and prints a summary table.

Baseline: a 0.5 m^3 reservoir charged from cabin conditions (1 atm, 300 K) to an
8 bar pressure switch at 20 g/s, compressor efficiency 0.80, passive cooling hA = 5 W/K.
One parameter is varied per study.
"""

import os
import numpy as np
from transient import TankParams, run_simulation, totals, min_isothermal_work
from validation import conservation_check
from viz import plot_sweep, INK2, ORANGE, VIOLET, BLUE

BASE = TankParams(P_max=8e5, t_end=2000.0)
OUT = "figures"
COLORS = {"Charge time [s]": INK2, "Peak reservoir T [K]": ORANGE, "Gas stored [kg]": VIOLET, "η_iso [%]": BLUE}

STUDIES = [
    ("eta_c", np.linspace(0.6, 0.95, 8), "Compressor efficiency η_c [-]", 1.0),
    ("mdot_in", np.linspace(0.005, 0.05, 8), "Compressor flow [g/s]", 1e3),
    ("P_max", np.linspace(3e5, 12e5, 8), "Shutoff pressure [bar]", 1e-5),
    ("hA", np.linspace(0.0, 40.0, 8), "Thermal control hA [W/K]", 1.0),
    ("V", np.linspace(0.1, 1.0, 8), "Reservoir volume [m³]", 1.0),
    ("T_amb", np.linspace(270.0, 320.0, 6), "Cabin temperature [K]", 1.0),
]


def metrics(r):
    tot = totals(r)
    return {"Charge time [s]": r["t"][-1], "Peak reservoir T [K]": r["T"].max(),
            "Compressor energy [kJ]": tot["W_comp"] / 1e3, "Gas stored [kg]": tot["dm"],
            "η_iso [%]": 100 * min_isothermal_work(r) / tot["W_comp"]}


def run_study(name, values):
    rows, worst = [], 0.0
    for v in values:
        p = BASE.copy(**{name: float(v)})
        if name == "T_amb":
            p.T_init = float(v)       # reservoir starts in equilibrium with the cabin
        r = run_simulation(p, n_points=1501)
        rows.append(metrics(r))
        c = conservation_check(r)
        worst = max(worst, c["mass_rel_error"], c["system_energy_rel_error"])
    return rows, worst


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for i, (name, values, label, scale) in enumerate(STUDIES, 1):
        rows, err = run_study(name, values)
        ys = {k: np.array([row[k] for row in rows]) for k in COLORS}
        fig = plot_sweep(values * scale, ys, COLORS, label, f"Investigation {i}: effect of {label.split(' [')[0].lower()}")
        fig.savefig(f"{OUT}/investigation_{i}_{name}.png", dpi=150)
        print(f"\nInvestigation {i}: {label}   (worst conservation error {err:.1e})")
        print("   value | " + " | ".join(f"{k:>22s}" for k in rows[0]))
        for v, row in zip(values, rows):
            print(f"{v * scale:8.3f} | " + " | ".join(f"{x:22.2f}" for x in row.values()))
    print(f"\nFigures saved to ./{OUT}/")
