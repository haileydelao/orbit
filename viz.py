"""
viz.py -- Visualization and animation (Matplotlib).

Every function returns a Figure, so the same code feeds the Streamlit app
(st.pyplot) and the report figures (fig.savefig).

Color system, used everywhere:
    blue        pressure, compressor, compressor power
    orange      reservoir gas temperature
    red-brown   compressor discharge temperature
    teal        thermal control / heat removed
    violet      gas mass
    green/amber status only (nominal / caution)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Rectangle
from matplotlib.colors import LinearSegmentedColormap

from transient import totals
from missions import RESERVOIR_T_LIMIT, DISCHARGE_T_LIMIT

BLUE, ORANGE, REDBROWN, TEAL, VIOLET, LIGHTBLUE = "#257de0", "#f47230", "#b8461a", "#00a383", "#6a4ce2", "#7fb2ee"
NAVY, INK, INK2, GRID, PIPE, PANEL2, PANEL = "#0b1f4b", "#0f1626", "#566078", "#dde2ec", "#9aa3b5", "#f7f9fc", "white"
OK, WARN, ALERT, MOL = "#0f7b3a", "#9a6200", "#c0262d", "#0b1f4b"
# Gas temperature: pale blue (cabin) -> deep red (hot)
T_CMAP = LinearSegmentedColormap.from_list("gasT", ["#dbe9fb", "#fde2c4", "#f8a565", "#e35d2a", "#9e1f10"])
T_RANGE = (290.0, 620.0)

_RC = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
       "grid.linewidth": 0.8, "lines.linewidth": 2.0, "legend.frameon": False, "figure.dpi": 110}

# Two looks for the same color system: "light" (report figures) and "dark" (the app's mission-control screens).
THEMES = {
    "light": dict(BLUE="#257de0", ORANGE="#f47230", REDBROWN="#b8461a", TEAL="#00a383", VIOLET="#6a4ce2",
                  NAVY="#0b1f4b", INK="#0f1626", INK2="#566078", GRID="#dde2ec", PIPE="#9aa3b5", PANEL2="#f7f9fc",
                  PANEL="white", OK="#0f7b3a", WARN="#9a6200", ALERT="#c0262d", MOL="#0b1f4b", BG="white"),
    "dark": dict(BLUE="#4da3ff", ORANGE="#ff8a3d", REDBROWN="#ff5c39", TEAL="#22d3a6", VIOLET="#a78bfa",
                 NAVY="#8fb4ff", INK="#e8eeff", INK2="#93a4c8", GRID="#1f2c4d", PIPE="#58698f", PANEL2="#0b1530",
                 PANEL="#111e40", OK="#34d27b", WARN="#ffb020", ALERT="#ff4d5e", MOL="#0b1f4b", BG="#0a1228"),
}


def set_theme(name="light"):
    """Switch every figure function between the report look and the app's dark console look."""
    th = THEMES[name]
    globals().update({k: v for k, v in th.items() if k != "BG"})
    plt.rcParams.update(_RC)
    plt.rcParams.update({"axes.edgecolor": th["INK2"], "axes.labelcolor": th["INK"], "xtick.color": th["INK2"],
                         "ytick.color": th["INK2"], "grid.color": th["GRID"], "text.color": th["INK"],
                         "figure.facecolor": th["BG"], "axes.facecolor": th["BG"], "savefig.facecolor": th["BG"],
                         "axes.titlecolor": th["INK"], "legend.labelcolor": th["INK"]})


set_theme("light")


def gas_color(T):
    lo, hi = T_RANGE
    return T_CMAP(np.clip((T - lo) / (hi - lo), 0, 1))


def mmss(s):
    return f"{int(s // 60)}:{int(s % 60):02d}"


# --------------------------------------------------------------------------
# Animated schematic: spacecraft module cutaway (one frame)
# --------------------------------------------------------------------------
def vessel_dims(V):
    """Diameter and overall length [m] of a capsule (cylinder + two hemispherical ends) of volume V,
    with length = 2.4 x diameter:  V = (pi/4) D^2 (1.4 D) + (pi/6) D^3."""
    D = (V / (np.pi / 4 * 1.4 + np.pi / 6)) ** (1 / 3)
    return D, 2.4 * D


_RNG = np.random.default_rng(7)
_MOL = _RNG.uniform(0, 1, (400, 2))          # fixed molecule seeds (positions within the vessel)
_PH = _RNG.uniform(0, 2 * np.pi, (400, 2))   # fixed motion phases


def draw_state(s: dict, figsize=(10, 4.2)):
    """Draw one frame of the system from a state dict (used by playback and the live console).

    Keys: t, P, T, T2, m, W, Q, mdot_in (reaching the reservoir), mdot_set, mdot_out, running,
    blocked (fraction 0-1), note (str), anim_t (animation clock), and p (TankParams).
    Numbers that the app already shows in its readout strip are not repeated here; the drawing
    carries the physics: flow direction, density change, molecules, heat leaving, scale.
    """
    p, g = s["p"], s["p"].gas
    t, P, T, T2, m = s["t"], s["P"], s["T"], s["T2"], s["m"]
    running, blocked = s["running"], s["blocked"]
    ta = s.get("anim_t", t)
    rho1 = p.P_amb / (g.R * p.T_amb)                    # compressor inlet density
    rho2 = P / (g.R * T2) if running else rho1          # discharge density (at reservoir pressure)
    yl = 2.1                                            # centerline of the supply line

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis("off"); ax.set_aspect("equal")
    ax.add_patch(FancyBboxPatch((0.06, 0.06), 9.88, 4.08, boxstyle="round,pad=0,rounding_size=0.35",
                                fc=PANEL2, ec=GRID, lw=1.5, zorder=0))

    def label(x, y, txt, size=8.5, color=None, **kw):
        ax.text(x, y, txt, fontsize=size, color=color or INK2, zorder=6, **kw)

    def chip(x, y, txt, color):
        ax.text(x, y, txt, ha="center", va="center", fontsize=7.5, weight="bold", color=color, zorder=6,
                bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.25", fc=PANEL2, ec=color, lw=1))

    # porthole: the station is in orbit
    ax.add_patch(Circle((0.75, 3.45), 0.42, fc=PIPE, zorder=1))
    ax.add_patch(Circle((0.75, 3.45), 0.36, fc="#030713", zorder=2))
    for sx, sy in _MOL[:24] * 0.5 - 0.25:
        if sx * sx + sy * sy < 0.09:
            ax.plot(0.75 + sx, 3.55 + sy, ".", color="white", ms=1.6, zorder=3)
    earth = Circle((0.62, 2.45), 0.95, fc="#1b5fb5", zorder=3)
    earth.set_clip_path(Circle((0.75, 3.45), 0.36, transform=ax.transData))
    ax.add_patch(earth)

    # reservoir to scale: 1 m = SCALE drawing units
    SCALE = 1.1
    D, H = vessel_dims(p.V)
    w, h = D * SCALE, H * SCALE
    cx = 6.55
    y0 = float(np.clip(yl - h / 2, 0.85, 4.0 - h))
    xl, xr = cx - w / 2, cx + w / 2

    # pipes with printed flow chevrons
    ax.plot([0.25, 1.55], [yl, yl], color=PIPE, lw=9, solid_capstyle="round", zorder=1)
    ax.plot([2.95, xl], [yl, yl], color=PIPE, lw=8, solid_capstyle="butt", zorder=1)
    vx = (2.95 + xl) / 2
    for x in list(np.arange(0.5, 1.45, 0.42)) + [x for x in np.arange(3.25, xl - 0.12, 0.42) if abs(x - vx) > 0.3]:
        ax.text(x, yl, "›", ha="center", va="center", fontsize=11, color=PANEL2, weight="bold", alpha=0.85, zorder=2)
    if p.mdot_out > 0:
        ya = y0 + min(0.3, h / 4)
        ax.plot([xr - 0.05, 8.05, 8.05, 8.45], [ya, ya, 0.95, 0.95], color=PIPE, lw=6, solid_joinstyle="round", zorder=1)

    # moving gas parcels: speed from continuity (u = mdot / rho A), so they slow and bunch after compression
    if running:
        u1 = 25 * s["mdot_set"]
        u2 = 25 * s["mdot_in"] * rho1 / max(rho2, 1e-9)
        L1, L2 = 1.3, xl - 2.95
        n1 = 4
        n2 = int(np.clip(round(n1 / L1 * L2 * rho2 / rho1), 3, 40))
        xs1 = 0.25 + ((np.arange(n1) / n1 + u1 * ta / L1) % 1.0) * L1
        xs2 = 2.95 + ((np.arange(n2) / n2 + u2 * ta / L2) % 1.0) * L2
        ax.scatter(xs1, np.full(n1, yl), s=40, marker=">", color=gas_color(p.T_amb), edgecolor=PANEL2, lw=0.6, zorder=3)
        ax.scatter(xs2, np.full(n2, yl), s=40, marker=">", color=gas_color(T2), edgecolor=PANEL2, lw=0.6, zorder=3)
    if s["mdot_out"] > 0 and p.mdot_out > 0:
        ya = y0 + min(0.3, h / 4)
        Lh, Lv, Lh2 = 8.05 - xr, ya - 0.95, 0.4
        L = Lh + Lv + Lh2
        d = ((np.arange(4) / 4 + 25 * s["mdot_out"] * ta / L) % 1.0) * L
        for dd in d:
            if dd < Lh:
                x_, y_, mk = xr + dd, ya, ">"
            elif dd < Lh + Lv:
                x_, y_, mk = 8.05, ya - (dd - Lh), "v"
            else:
                x_, y_, mk = 8.05 + dd - Lh - Lv, 0.95, ">"
            ax.scatter([x_], [y_], s=32, marker=mk, color=gas_color(T), edgecolor=PANEL2, lw=0.6, zorder=3)

    # inlet and discharge states (density shows the flow is compressible)
    label(0.25, yl + 0.28, "Cabin air in")
    label(0.25, yl - 0.42, f"ρ₁ {rho1:.2f} kg/m³")
    label(0.25, yl - 0.66, f"{p.P_amb / 1e5:.2f} bar · {p.T_amb:.0f} K", size=7.5)
    label(3.1, yl + 0.28, f"Discharge  T₂ {T2:.0f} K", color=REDBROWN if running else INK2)
    label(3.1, yl - 0.42, f"ρ₂ {rho2:.2f} kg/m³" + (f"  ·  ρ₂/ρ₁ = {rho2 / rho1:.1f}  (compressible)" if running else ""))

    # line valve (bowtie); red when blocked
    vs = 0.15
    vcol = ALERT if blocked > 0 else PIPE
    for sgn in (-1, 1):
        ax.add_patch(Polygon([[vx + sgn * vs, yl + vs], [vx, yl], [vx + sgn * vs, yl - vs]], closed=True,
                             fc=vcol, ec=PANEL2, lw=1, zorder=4))
    if blocked > 0:
        chip(vx, yl + 0.62, f"VALVE {blocked * 100:.0f} % BLOCKED", ALERT)

    # compressor C-1 (steady-flow device)
    ax.add_patch(Polygon([[1.55, 3.0], [2.95, 2.6], [2.95, 1.6], [1.55, 1.2]], closed=True,
                         fc=BLUE if running else PIPE, ec=PANEL2, lw=1.5, zorder=2))
    ax.text(2.25, 2.1, "C-1", ha="center", va="center", fontsize=12, weight="bold", color="white", zorder=6)
    ax.text(2.25, 3.2, f"Ẇ  {s['W'] / 1e3:.2f} kW", ha="center", fontsize=10, weight="bold", color=BLUE if running else INK2, zorder=6)
    chip(2.25, 0.88, f"SSSF COMPRESSOR · η {p.eta_c:.2f}", BLUE)
    if not running:
        label(2.25, 0.5, "off", ha="center")

    # thermal-control fins (count ~ hA) and heat leaving
    nf = int(round(np.clip(p.hA / 6, 1, 10)))
    ys = np.linspace(y0 + 0.22, y0 + h - 0.22, nf) if nf > 1 else [y0 + h / 2]
    for y in ys:
        ax.plot([xl - 0.24, xl], [y, y], color=TEAL, lw=2.2, solid_capstyle="round", zorder=1)
        ax.plot([xr, xr + 0.24], [y, y], color=TEAL, lw=2.2, solid_capstyle="round", zorder=1)
    if s["Q"] > 20:
        a = 0.18 + 0.1 * (np.sin(4 * ta) + 1) / 2          # arrows pulse while heat flows
        for yy in (y0 + h * 0.35, y0 + h * 0.65):
            ax.annotate("", xy=(xr + 0.32 + a, yy), xytext=(xr + 0.3, yy), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4), zorder=5)
            ax.annotate("", xy=(xl - 0.32 - a, yy), xytext=(xl - 0.3, yy), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4), zorder=5)
    label(xl - 0.12, min(y0 + h - 0.05, 3.8), f"Q̇ out {s['Q'] / 1e3:.2f} kW", color=TEAL, weight="bold", ha="right")

    # the reservoir and its molecules (count ~ density, jiggle ~ sqrt(T))
    ax.add_patch(FancyBboxPatch((xl, y0), w, h, boxstyle=f"round,pad=0,rounding_size={w / 2 * 0.999}",
                                fc=gas_color(T), ec=PANEL2, lw=2, zorder=2))
    rho_res = m / p.V
    n_mol = int(np.clip(round(9 * rho_res * w * h), 4, 400))
    amp = 0.035 * np.sqrt(T / 300)
    om = 2.0 * np.sqrt(T / 300)
    mx = xl + 0.1 + _MOL[:n_mol, 0] * (w - 0.2) + amp * np.sin(om * ta + _PH[:n_mol, 0])
    my = y0 + 0.1 + _MOL[:n_mol, 1] * (h - 0.2) + amp * np.sin(1.3 * om * ta + _PH[:n_mol, 1])
    r_ = w / 2
    inside = ((my >= y0 + r_) & (my <= y0 + h - r_)) | ((mx - cx) ** 2 + (my - (y0 + r_)) ** 2 <= (r_ - 0.07) ** 2) \
        | ((mx - cx) ** 2 + (my - (y0 + h - r_)) ** 2 <= (r_ - 0.07) ** 2)
    ax.scatter(mx[inside], my[inside], s=6, color=MOL, alpha=0.65, lw=0, zorder=3)
    chip(cx, max(y0 - 0.25, 0.3), "TRANSIENT CONTROL VOLUME", ORANGE)
    label(cx, max(y0 - 0.25, 0.3) - 0.3, f"R-1 · {p.V:.2f} m³ · Ø{D:.2f} × {H:.2f} m (to scale)", ha="center", size=8)

    # pressure gauge: arc to 1.2 x switch setting, switch tick, needle
    gx, gy, gr = 8.95, 3.05, 0.62
    ax.add_patch(Circle((gx, gy), gr, fc=PANEL, ec=GRID, lw=1.5, zorder=3))
    th = np.linspace(np.pi * 1.25, -np.pi * 0.25, 60)
    ax.plot(gx + 0.5 * np.cos(th), gy + 0.5 * np.sin(th), color=GRID, lw=4, solid_capstyle="round", zorder=4)
    frac = float(np.clip(P / (1.2 * p.P_max), 0, 1))
    thp = np.linspace(np.pi * 1.25, np.pi * (1.25 - 1.5 * frac), 40)
    ax.plot(gx + 0.5 * np.cos(thp), gy + 0.5 * np.sin(thp), color=BLUE, lw=4, solid_capstyle="round", zorder=5)
    tsw = np.pi * (1.25 - 1.5 / 1.2)
    ax.plot([gx + 0.42 * np.cos(tsw), gx + 0.6 * np.cos(tsw)], [gy + 0.42 * np.sin(tsw), gy + 0.6 * np.sin(tsw)],
            color=WARN, lw=2, zorder=5)
    ang = np.pi * (1.25 - 1.5 * frac)
    ax.plot([gx, gx + 0.4 * np.cos(ang)], [gy, gy + 0.4 * np.sin(ang)], color=INK, lw=2, zorder=6)
    ax.add_patch(Circle((gx, gy), 0.05, fc=INK, zorder=7))
    ax.text(gx, gy - 0.3, f"{P / 1e5:.2f}", ha="center", fontsize=11, weight="bold", color=INK, zorder=7)
    label(gx, gy - 0.48, "bar", ha="center", size=7.5)
    label(gx, gy + 0.68, "RESERVOIR PRESSURE", ha="center", size=7, weight="bold")
    label(gx + 0.66, gy - 0.25, "switch", size=6.5, color=WARN)

    # actuators
    if p.mdot_out > 0:
        ax.add_patch(FancyBboxPatch((8.45, 0.7), 1.0, 0.5, boxstyle="round,pad=0,rounding_size=0.08", fc=PANEL, ec=GRID, lw=1.2, zorder=2))
        ax.text(8.95, 1.0, "Actuators", ha="center", fontsize=8, weight="bold", color=INK, zorder=6)
        label(8.95, 0.8, f"{s['mdot_out'] * 1e3:.1f} g/s", ha="center", size=7.5)

    # scale bar
    ax.plot([8.4, 8.4 + SCALE], [0.32, 0.32], color=INK2, lw=1.6)
    for xx in (8.4, 8.4 + SCALE):
        ax.plot([xx, xx], [0.26, 0.38], color=INK2, lw=1.6)
    label(8.4 + SCALE / 2, 0.42, "1 m", ha="center", size=7.5)

    if s.get("note"):
        label(0.25, 0.3, s["note"], size=8)
    fig.tight_layout(pad=0.1)
    return fig


def draw_schematic(r: dict, i: int, figsize=(10, 4.2), anim_t=None):
    """One frame of a solved run (playback). anim_t drives the particle motion (defaults to the frame index)."""
    p = r["params"]
    running = i < len(r["t"]) - 1 or r["stop_reason"] == "time limit"
    blocked = 0.0
    if p.fault_start is not None and r["blocked"][i]:
        blocked = p.fault_frac
    return draw_state({
        "p": p, "t": r["t"][i], "P": r["P"][i], "T": r["T"][i], "T2": r["T2"][i], "m": r["m"][i],
        "W": r["W_comp_dot"][i] if running else 0.0, "Q": r["Q_loss_dot"][i],
        "mdot_in": r["mdot_in"][i] if running else 0.0, "mdot_set": p.mdot_in if running else 0.0,
        "mdot_out": r["mdot_out"][i], "running": running, "blocked": blocked,
        "note": "" if running else f"stopped: {r['stop_reason']}",
        "anim_t": 0.6 * i * 100 / len(r["t"]) if anim_t is None else anim_t,
    }, figsize)


# --------------------------------------------------------------------------
# Telemetry charts
# --------------------------------------------------------------------------
def plot_histories(r: dict, i: int | None = None, P_target=None, T_limit=None, W_max=None, figsize=(10, 6.2)):
    t = r["t"]
    fig, axs = plt.subplots(2, 2, figsize=figsize, sharex=True)
    (aP, aT), (am, aW) = axs
    aP.plot(t, r["P"] / 1e5, color=BLUE); aP.set_ylabel("Reservoir pressure [bar]")
    if P_target:
        aP.axhline(P_target / 1e5, color=INK2, ls="--", lw=1); aP.text(t[0], P_target / 1e5, " target", va="bottom", color=INK2, fontsize=8.5)
    aT.plot(t, r["T"], color=ORANGE, label="Reservoir gas T")
    aT.plot(t, r["T2"], color=REDBROWN, label="Compressor discharge T₂")
    if T_limit:
        aT.axhline(T_limit, color=INK2, ls="--", lw=1); aT.text(t[0], T_limit, " reservoir limit", va="bottom", color=INK2, fontsize=8.5)
    aT.set_ylabel("Temperature [K]"); aT.legend(fontsize=8.5, loc="lower right")
    am.plot(t, r["m"], color=VIOLET); am.set_ylabel("Gas stored [kg]"); am.set_xlabel("Time [s]")
    aW.plot(t, r["W_comp_dot"] / 1e3, color=BLUE, label="Compressor power in")
    aW.plot(t, r["Q_loss_dot"] / 1e3, color=TEAL, label="Thermal control heat out")
    if W_max:
        aW.axhline(W_max / 1e3, color=INK2, ls="--", lw=1); aW.text(t[0], W_max / 1e3, " power budget", va="bottom", color=INK2, fontsize=8.5)
    aW.set_ylabel("Power [kW]"); aW.set_xlabel("Time [s]"); aW.legend(fontsize=8.5, loc="upper left")
    if i is not None:
        for a in axs.flat:
            a.axvline(t[i], color=INK2, lw=1, alpha=0.6)
    fig.tight_layout()
    return fig


def plot_energy_balance(r: dict, figsize=(7, 3.2)):
    """Whole-system first law: where the compressor work went [kJ]."""
    tot = totals(r)
    p = r["params"]
    flow = tot["M_in"] * p.gas.h(p.T_amb) - tot["H_out"]
    labels = ["Compressor work in", "Net enthalpy carried in by flow", "Thermal control heat out", "Stored: ΔU of reservoir gas"]
    vals = np.array([tot["W_comp"], flow, -tot["Q_loss"], tot["dU"]]) / 1e3
    colors = [BLUE, LIGHTBLUE, TEAL, ORANGE]
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=colors, height=0.6)
    ax.set_axisbelow(True)
    span = vals.max() - min(vals.min(), 0)
    for yi, v in zip(y, vals):
        if v >= 0:
            ax.text(v, yi, f" {v:,.1f} kJ", va="center", ha="left", color=INK, fontsize=9)
        elif abs(v) > 0.18 * span:
            ax.text(v / 2, yi, f"{v:,.1f} kJ", va="center", ha="center", color="white", fontsize=9, weight="bold")
        else:
            ax.text(0, yi, f" {v:,.1f} kJ", va="center", ha="left", color=INK, fontsize=9)
    ax.set_yticks(y, labels); ax.axvline(0, color=INK2, lw=1); ax.set_xlabel("Energy [kJ]")
    resid = tot["dU"] - (tot["W_comp"] + flow - tot["Q_loss"])
    ax.set_title(f"System energy balance (residual {resid / 1e3:+.2e} kJ)", loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(0, vals.min()) * 1.1 - 1, vals.max() * 1.3 + 1)
    fig.tight_layout()
    return fig


def plot_sssf_vs_transient(r: dict, i: int | None = None, figsize=(10, 3.6)):
    """Steady-flow vs transient behavior, side by side.

    Compressor (SSSF): no storage, so mass in = mass out and W + mdot*h1 - mdot*h2 = 0 at every instant.
    Reservoir (transient CV): mass and internal energy accumulate, dm/dt and dU/dt are not zero.
    """
    p, t = r["params"], r["t"]
    mdot = r["mdot_in"]                                  # what the compressor delivers (less while the valve is blocked)
    dm_dt = mdot - r["mdot_out"]                          # mass balance of the reservoir
    dU_dt = r["H_in_dot"] - r["H_out_dot"] - r["Q_loss_dot"]   # first law of the reservoir
    comp_storage = r["W_comp_dot"] + mdot * p.gas.h(p.T_amb) - mdot * p.gas.h(r["T2"])   # = 0 for SSSF
    if p.fixed_T_in is not None:
        comp_storage = np.zeros_like(t)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=figsize)
    a1.plot(t, mdot * 1e3, color=BLUE, label="Compressor: in = out (SSSF)")
    a1.plot(t, dm_dt * 1e3, color=VIOLET, label="Reservoir: dm/dt (stored)")
    a1.set_ylabel("Mass rate [g/s]"); a1.set_xlabel("Time [s]"); a1.set_ylim(bottom=0); a1.legend(fontsize=8.5, loc="lower right")
    a1.set_title("Mass", loc="left", fontsize=10, color=INK)
    a2.plot(t, comp_storage / 1e3, color=BLUE, label="Compressor: energy stored (= 0)")
    a2.plot(t, dU_dt / 1e3, color=ORANGE, label="Reservoir: dU/dt")
    a2.set_ylabel("Energy storage rate [kW]"); a2.set_xlabel("Time [s]"); a2.legend(fontsize=8.5)
    a2.set_title("Energy", loc="left", fontsize=10, color=INK)
    if i is not None:
        for a in (a1, a2):
            a.axvline(t[i], color=INK2, lw=1, alpha=0.6)
    fig.tight_layout()
    return fig


def plot_comparison(rA: dict, rB: dict, labels=("Strategy A", "Strategy B"), figsize=(10, 6.2)):
    """Categorical A/B colors: blue and violet."""
    fig, axs = plt.subplots(2, 2, figsize=figsize, sharex=True)
    specs = [("P", 1e5, "Reservoir pressure [bar]"), ("T", 1, "Reservoir temperature [K]"),
             ("m", 1, "Gas stored [kg]"), ("W_comp_dot", 1e3, "Compressor power [kW]")]
    for a, (key, scale, ylab) in zip(axs.flat, specs):
        for r, lab, c in [(rA, labels[0], BLUE), (rB, labels[1], VIOLET)]:
            a.plot(r["t"], r[key] / scale, color=c, label=lab)
        a.set_ylabel(ylab)
    axs[0, 0].legend(fontsize=9)
    for a in axs[1]:
        a.set_xlabel("Time [s]")
    fig.tight_layout()
    return fig


def plot_sweep(x, ys: dict, colors: dict, xlabel: str, title: str, figsize=(13, 3.2)):
    """Small multiples: one panel per output, each in its quantity's color."""
    fig, axs = plt.subplots(1, len(ys), figsize=figsize)
    for a, (ylab, y) in zip(np.atleast_1d(axs), ys.items()):
        a.plot(x, y, color=colors[ylab], marker="o", ms=5)
        a.set_xlabel(xlabel); a.set_ylabel(ylab)
        lo, hi = float(np.min(y)), float(np.max(y))
        if hi - lo < 1e-3 * max(abs(hi), 1):      # flat result: show a ±1 % window instead of noise
            c = (hi + lo) / 2; a.set_ylim(c * 0.99, c * 1.01)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return fig
