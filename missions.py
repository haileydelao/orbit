"""
missions.py -- Game mechanics: ORBIT mission definitions, operating-limit warnings,
pass/fail evaluation and engineering-based scoring.

Scoring (handout: scores must use engineering criteria):
    * A mission is PASSED only if every requirement and limit is met.
    * A passed mission scores its isothermal charging efficiency, in percent:
          eta_iso = W_min / W_comp      (balances.min_isothermal_work)
      100 would be a perfect, reversible compressor; real single-stage units land around 40-60.
"""

from dataclasses import dataclass
from transient import TankParams, totals, min_isothermal_work

RESERVOIR_T_LIMIT = 450.0    # K, assumed reservoir rating
DISCHARGE_T_LIMIT = 600.0    # K, assumed compressor discharge limit


@dataclass
class Mission:
    code: str
    name: str
    briefing: str
    fixed: dict                          # parameters locked by the mission
    free: dict                           # control -> (min, max, default) in SI
    hint: str
    P_target: float | None = None        # Pa, must be reached
    m_target: float | None = None        # kg, must be stored
    time_limit: float | None = None      # s
    T_max: float | None = None           # K, never exceed
    W_max: float | None = None           # W, compressor power budget
    success: str = "Mission complete."

    def params(self, choices: dict) -> TankParams:
        p = TankParams(**self.fixed, **choices)
        if self.m_target is not None:
            p.m_stop = self.m_target
        if self.P_target is not None and "P_max" not in self.fixed:
            p.P_max = self.P_target
        return p


MISSIONS = [
    Mission("OPS-1", "EVA prep",
            "A spacewalk starts in 90 seconds and the 0.5 m³ reservoir must hold 8 bar for the suit-servicing "
            "line. The reservoir is rated to 450 K, so the charging rate must be limited.",
            fixed=dict(V=0.5, eta_c=0.80, t_end=180.0),
            free={"mdot_in": (0.005, 0.05, 0.02), "hA": (5.0, 60.0, 5.0)},
            hint="Compression heats the gas, and only the thermal-control loop removes it. "
                 "How do charging speed and hA trade off?",
            P_target=8e5, time_limit=90.0, T_max=450.0, success="Line charged. EVA cleared to proceed."),
    Mission("OPS-2", "Recover the airlock air",
            "After a spacewalk the depress pump moves the airlock's air into storage instead of venting it to "
            "space. Recover 3.5 kg within 300 s. The pressure switch trips at 10 bar, and if it trips first the "
            "rest of the air is lost.",
            fixed=dict(V=0.5, eta_c=0.80, P_max=10e5, t_end=300.0),
            free={"mdot_in": (0.005, 0.05, 0.02), "hA": (5.0, 40.0, 5.0)},
            hint="P = mRT/V. To fit more mass under the same pressure, the gas has to be cooler.",
            m_target=3.5, time_limit=300.0, success="Airlock air recovered. Nothing vented to space."),
    Mission("OPS-3", "Actuators running",
            "Pneumatic actuators draw 10 g/s the whole time. Bring the reservoir from cabin pressure to 7 bar "
            "within 240 s without exceeding 440 K.",
            fixed=dict(V=0.5, mdot_out=0.010, t_end=240.0),
            free={"mdot_in": (0.005, 0.06, 0.02), "hA": (5.0, 40.0, 5.0), "eta_c": (0.65, 0.90, 0.80)},
            hint="The reservoir only gains gas at mdot_in - mdot_out. A more efficient compressor also "
                 "discharges cooler gas.",
            P_target=7e5, time_limit=240.0, T_max=440.0, success="Actuators held pressure. System nominal."),
    Mission("OPS-4", "Power budget",
            "The solar arrays are shadowed and the compressor may draw at most 3.0 kW. Charge the reservoir to "
            "6 bar within 240 s, keeping it at or below 450 K.",
            fixed=dict(V=0.5, P_max=6e5, t_end=240.0),
            free={"mdot_in": (0.005, 0.05, 0.02), "eta_c": (0.65, 0.90, 0.80), "hA": (5.0, 40.0, 5.0)},
            hint="Compressor power is mdot x cp x (T2 - T1), and it peaks at the end, when the pressure ratio is "
                 "highest. Slow down, or make each kilogram cheaper.",
            P_target=6e5, time_limit=240.0, T_max=450.0, W_max=3000.0, success="On budget, on time. Power bus nominal."),
    Mission("OPS-5", "Valve anomaly",
            "Charge the reservoir to 8 bar within 150 s without exceeding 450 K. Warning from engineering: at 20 s the "
            "discharge valve will stick 80 % closed and stay that way for a full minute.",
            fixed=dict(V=0.5, eta_c=0.80, t_end=150.0, fault_start=20.0, fault_end=80.0, fault_frac=0.8),
            free={"mdot_in": (0.005, 0.06, 0.02), "hA": (5.0, 60.0, 5.0)},
            hint="While the valve is stuck, little flow reaches the reservoir, so that minute is largely lost. The time must be "
                 "recovered before and after the fault without overheating the gas.",
            P_target=8e5, time_limit=150.0, T_max=450.0, success="Anomaly handled. Line pressure restored on schedule."),
]


# --------------------------------------------------------------------------
# Live mission (played in the Live console, with the operator in the loop)
# --------------------------------------------------------------------------
@dataclass
class LiveMission:
    code: str = "OPS-6"
    name: str = "Hold the line (live)"
    briefing: str = ("Actuators draw 15 g/s for the whole 5-minute run, and the discharge valve may block without "
                     "warning. Keep the reservoir between 6 and 7 bar for at least 2 minutes in total, never above "
                     "8 bar, and never above 450 K. You control the compressor, its flow, the thermal-control loop "
                     "and the valve bypass while it runs.")
    P_low: float = 6e5
    P_high: float = 7e5
    P_abort: float = 8e5
    T_max: float = 450.0
    hold_required: float = 120.0      # s inside the band
    duration: float = 300.0           # s of simulated time
    demand: float = 0.015             # kg/s actuator draw


LIVE_MISSION = LiveMission()


def evaluate_live(h: dict, lm: LiveMission = LIVE_MISSION) -> dict:
    """Score a live run from its recorded history h (lists t, P, T, W).

    Requirements: time inside the band >= hold_required, P never above P_abort, T never above T_max.
    Score (engineering criterion, system stability): percent of the time since the band was first
    reached that the reservoir stayed inside it.
    """
    import numpy as np
    t, P, T = (np.asarray(h[k]) for k in ("t", "P", "T"))
    dt = np.diff(t, prepend=t[0])
    inside = (P >= lm.P_low) & (P <= lm.P_high)
    held = float(dt[inside].sum())
    first = t[inside.argmax()] if inside.any() else None
    since = float(t[-1] - first) if first is not None else 0.0
    checks = [
        (f"Hold {lm.P_low / 1e5:.0f}-{lm.P_high / 1e5:.0f} bar for {lm.hold_required:.0f} s", held >= lm.hold_required, f"{held:.0f} s"),
        (f"Never above {lm.P_abort / 1e5:.0f} bar", bool(P.max() <= lm.P_abort), f"peak {P.max() / 1e5:.2f} bar"),
        (f"Reservoir at or below {lm.T_max:.0f} K", bool(T.max() <= lm.T_max), f"peak {T.max():.0f} K"),
    ]
    passed = all(ok for _, ok, _ in checks)
    stability = held / since if since > 0 else 0.0
    W = np.asarray(h["W"])
    return {"passed": passed, "checks": checks, "stability": stability,
            "score": round(100 * stability) if passed else 0,
            "energy_kJ": float(np.sum(W * dt)) / 1e3,
            "message": "Pressure band maintained. Actuator supply uninterrupted." if passed else
                       ("Over-pressure: relief valve vented." if P.max() > lm.P_abort else
                        "Over-temperature: reservoir taken offline." if T.max() > lm.T_max else
                        "Not enough time in the pressure band.")}


def warnings(r: dict) -> list[str]:
    """Operating-limit and physical-validity warnings for any run."""
    p, w = r["params"], []
    if r["T"].max() > RESERVOIR_T_LIMIT:
        w.append(f"Reservoir hit {r['T'].max():.0f} K (rated {RESERVOIR_T_LIMIT:.0f} K).")
    if p.fixed_T_in is None and r["T2"].max() > DISCHARGE_T_LIMIT:
        w.append(f"Compressor discharge hit {r['T2'].max():.0f} K (limit {DISCHARGE_T_LIMIT:.0f} K): "
                 "a real unit would need two stages here.")
    if p.mdot_out >= p.mdot_in:
        w.append("Actuator demand ≥ compressor flow: the reservoir can't charge.")
    if r["stop_reason"] == "time limit" and p.mdot_in > p.mdot_out:
        w.append("Run ended on its time limit before the pressure switch tripped.")
    return w


def failure_message(m: Mission, checks) -> str:
    missed = next(lab for lab, ok, _ in checks if not ok)
    if "power" in missed:
        return "Power bus overload: compressor tripped."
    if "at or below" in missed:
        return "Over-temperature: reservoir taken offline."
    if m.code == "OPS-5" and "Within" in missed:
        return "The valve fault cost too much time. Mission failed."
    if m.code == "OPS-2":
        return "Pressure switch tripped first: air vented to space."
    return "Target not reached in time. Mission failed."


def evaluate(r: dict, m: Mission) -> dict:
    """Check every requirement; return pass/fail, per-check results, score and feedback."""
    tot = totals(r)
    t, P, T, mass = r["t"], r["P"], r["T"], r["m"]
    checks = []
    if m.P_target is not None:
        hit = P >= 0.999 * m.P_target
        reached = bool(hit.any())
        t_hit = float(t[hit.argmax()]) if reached else None
        checks.append((f"Reach {m.P_target / 1e5:.0f} bar", reached,
                       f"{P.max() / 1e5:.2f} bar" + (f" at {t_hit:.1f} s" if reached else "")))
        checks.append((f"Within {m.time_limit:.0f} s", reached and t_hit <= m.time_limit,
                       f"{t_hit:.1f} s" if reached else "not reached"))
    if m.m_target is not None:
        ok = r["stop_reason"] == "mass target reached"
        checks.append((f"Store {m.m_target:.1f} kg", ok, f"{mass[-1]:.3f} kg ({r['stop_reason']})"))
        checks.append((f"Within {m.time_limit:.0f} s", ok and t[-1] <= m.time_limit, f"{t[-1]:.1f} s"))
    if m.T_max is not None:
        checks.append((f"Reservoir at or below {m.T_max:.0f} K", T.max() <= m.T_max, f"peak {T.max():.1f} K"))
    if m.W_max is not None:
        Wp = r["W_comp_dot"].max()
        checks.append((f"Compressor power at or below {m.W_max / 1e3:.1f} kW", Wp <= m.W_max, f"peak {Wp / 1e3:.2f} kW"))

    passed = all(ok for _, ok, _ in checks)
    eta = min_isothermal_work(r) / tot["W_comp"] if tot["W_comp"] > 0 else 0.0
    return {
        "passed": passed, "checks": checks, "eta_iso": eta,
        "score": round(100 * eta) if passed else 0,
        "message": m.success if passed else failure_message(m, checks),
        "W_comp_kJ": tot["W_comp"] / 1e3,
        "specific_energy_kJ_per_kg": tot["W_comp"] / 1e3 / max(tot["dm"] + tot["M_out"], 1e-9),
    }
