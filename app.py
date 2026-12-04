"""
app.py -- ORBIT user interface (Streamlit). Run:  streamlit run app.py

This file contains ONLY user-interface controls and layout. Physics: properties.py,
steady_flow.py, balances.py, solver.py, transient.py. Checks: validation.py.
Game mechanics: missions.py. Visualization and animation: viz.py.

Playback: each run is solved once, accurately, when the user launches it;
the animation replays the solved history, so animation speed never affects the result.
The Live ops page instead advances the same equations step by step while the operator acts.
"""

import re
import time
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from transient import TankParams, run_simulation, totals, min_isothermal_work, live_step
from balances import reservoir_TP
from validation import conservation_check, analytic_adiabatic_fill_T, tolerance_check
from missions import MISSIONS, evaluate, warnings, RESERVOIR_T_LIMIT, LIVE_MISSION, evaluate_live
import viz
from viz import draw_schematic, draw_state, plot_histories, plot_energy_balance, plot_comparison, plot_sweep, plot_sssf_vs_transient, mmss
from steady_flow import compressor
from investigations import STUDIES, BASE, COLORS, metrics

st.set_page_config(page_title="ORBIT · Flight Control Training", page_icon="🛰️", layout="wide")
viz.set_theme("dark")   # mission-control look for every figure in the app
ss = st.session_state

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800;900&family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');
:root{--bg:#050914;--card:rgba(13,22,48,.72);--line:rgba(120,160,255,.18);--ink:#e8eeff;--ink2:#93a4c8;--blue:#4da3ff;--violet:#8b6cff;--teal:#22d3a6;--amber:#ffb020}
html, body, .stApp, .stMarkdown, p, li, label, button, input, textarea, td, th, .stCaption {font-family:'Inter',system-ui,sans-serif}
h1,h2,h3,h4,.mname{font-family:'Space Grotesk','Inter',sans-serif!important;letter-spacing:-.01em}
/* deep-space background with two drifting star layers */
.stApp{background:radial-gradient(1200px 600px at 85% -10%,rgba(77,163,255,.16),transparent 60%),
  radial-gradient(900px 500px at -10% 110%,rgba(139,108,255,.14),transparent 60%),#050914}
.stApp::before,.stApp::after{content:"";position:fixed;inset:-50%;pointer-events:none;z-index:0}
.stApp::before{background-image:
  radial-gradient(1px 1px at 20px 30px,#fff,transparent),radial-gradient(1px 1px at 120px 80px,#cfe0ff,transparent),
  radial-gradient(1.5px 1.5px at 200px 150px,#fff,transparent),radial-gradient(1px 1px at 300px 40px,#9fc2ff,transparent),
  radial-gradient(1px 1px at 380px 220px,#fff,transparent),radial-gradient(1.5px 1.5px at 60px 260px,#e6edff,transparent),
  radial-gradient(1px 1px at 250px 300px,#fff,transparent),radial-gradient(1px 1px at 150px 200px,#bcd3ff,transparent);
  background-size:400px 320px;opacity:.55;animation:drift 240s linear infinite}
.stApp::after{background-image:
  radial-gradient(2px 2px at 90px 120px,#fff,transparent),radial-gradient(1.5px 1.5px at 420px 60px,#ffe9c4,transparent),
  radial-gradient(2px 2px at 600px 380px,#cfe0ff,transparent),radial-gradient(1.5px 1.5px at 260px 460px,#fff,transparent);
  background-size:700px 520px;opacity:.7;animation:drift 160s linear infinite reverse,twinkle 5s ease-in-out infinite alternate}
@keyframes drift{from{transform:translate3d(0,0,0)}to{transform:translate3d(-400px,-320px,0)}}
@keyframes twinkle{from{opacity:.35}to{opacity:.85}}
[data-testid="stMain"]{position:relative;z-index:1}
[data-testid="stSidebar"]{z-index:2}
[data-testid="stHeader"]{background:transparent}
/* animations redraw in place: no gray-out while a frame is refreshing */
[data-stale="true"]{opacity:1!important;transition:none!important}
.stale-element{opacity:1!important}
.block-container{padding-top:1.2rem;padding-bottom:2rem;max-width:1480px}
[data-testid="stSidebar"]{background:rgba(5,9,20,.88);border-right:1px solid var(--line);backdrop-filter:blur(8px)}
[data-testid="stSidebar"] .block-container{padding-top:.8rem}
/* glass cards for every bordered container */
[data-testid="stVerticalBlockBorderWrapper"]{background:var(--card);border:1px solid var(--line)!important;border-radius:16px!important;
  backdrop-filter:blur(6px);box-shadow:0 10px 30px rgba(0,0,0,.25)}
.stButton>button{border-radius:10px;font-weight:600;border:1px solid var(--line);transition:all .15s}
.stButton>button:hover{transform:translateY(-1px);border-color:var(--blue);box-shadow:0 0 0 3px rgba(77,163,255,.15)}
.stButton>button[kind="primary"]{background:linear-gradient(90deg,#2f7ff0,#7a5cff);border:0;box-shadow:0 6px 18px rgba(77,120,255,.35)}
.stButton>button[kind="primary"]:hover{filter:brightness(1.12)}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:12px;background:rgba(13,22,48,.45)}
.stTabs [data-baseweb="tab"]{font-family:'Space Grotesk',sans-serif;font-weight:600}
/* hero with an animated orbit */
.hero{position:relative;overflow:hidden;background:linear-gradient(110deg,rgba(13,26,64,.95),rgba(24,40,96,.85) 55%,rgba(64,40,140,.75));
  border:1px solid var(--line);border-radius:20px;padding:22px 28px;display:flex;justify-content:space-between;align-items:center;gap:20px;margin-bottom:14px;
  box-shadow:0 20px 50px rgba(10,20,60,.45)}
.hero h1{font-family:'Orbitron',sans-serif!important;color:#fff;margin:2px 0 0;font-size:44px;font-weight:900;letter-spacing:.32em;
  text-shadow:0 0 24px rgba(77,163,255,.55)}
.hero .tag{color:#8fb4ff;font-size:11.5px;font-weight:700;letter-spacing:.22em;margin:0}
.hero .sub{color:#c8d3ee;margin:6px 0 0;font-size:15px;max-width:640px}
.planet{position:absolute;right:300px;top:50%;width:120px;height:120px;margin-top:-60px;border-radius:50%;
  background:radial-gradient(circle at 35% 30%,#7fc0ff,#1f5fd0 45%,#0c2a6b 75%);box-shadow:0 0 40px rgba(77,163,255,.45),inset -18px -14px 30px rgba(0,0,0,.45);opacity:.9}
.orbit{position:absolute;right:260px;top:50%;width:200px;height:200px;margin-top:-100px;border-radius:50%;border:1px dashed rgba(170,200,255,.35);
  animation:spin 14s linear infinite}
.orbit::after{content:"";position:absolute;top:-6px;left:50%;width:12px;height:12px;margin-left:-6px;border-radius:3px;background:#ffd36b;
  box-shadow:0 0 14px #ffd36b,0 0 4px #fff}
@keyframes spin{to{transform:rotate(360deg)}}
@media (max-width:1150px){.planet,.orbit{display:none}}
.rank{position:relative;z-index:2;background:rgba(5,9,20,.55);border:1px solid rgba(255,255,255,.18);border-radius:14px;padding:10px 16px;text-align:right;min-width:230px}
.rank .k{font-size:10px;letter-spacing:.18em;color:#9fb3e0}
.rank .v{font-family:'Space Grotesk',sans-serif;font-size:21px;font-weight:700;color:#fff}
.rank .s{font-size:12px;color:#c8d3ee}
.rank .bar{height:6px;border-radius:4px;background:rgba(255,255,255,.12);margin-top:6px;overflow:hidden}
.rank .bar i{display:block;height:100%;background:linear-gradient(90deg,#4da3ff,#a78bfa)}
.kick{font-family:'JetBrains Mono',monospace;font-weight:700;font-size:12px;letter-spacing:.16em;color:var(--blue);margin:0}
/* console readouts */
.ro{display:flex;gap:8px;flex-wrap:wrap;margin:4px 0 8px}
.ro div{background:linear-gradient(180deg,rgba(18,32,70,.95),rgba(10,18,40,.95));border:1px solid var(--line);color:#fff;border-radius:12px;padding:6px 12px;flex:1;min-width:100px}
.ro span{display:block;font-size:10px;color:#93a4c8;letter-spacing:.1em;text-transform:uppercase}
.ro b{font-family:'JetBrains Mono',monospace;font-size:19px;font-weight:700}
.ro div.warn{border-color:#ffb020;box-shadow:0 0 14px rgba(255,176,32,.35)}
.ro div.warn b{color:#ffcf6b}
.ro div.ok{border-color:#34d27b;box-shadow:0 0 14px rgba(52,210,123,.35)}
.ro div.ok b{color:#7ef0ac}
.step{display:flex;gap:12px;align-items:flex-start;margin:8px 0}
.step .n{background:linear-gradient(135deg,#2f7ff0,#7a5cff);color:#fff;border-radius:50%;width:26px;height:26px;flex:0 0 26px;text-align:center;
  font-family:'JetBrains Mono',monospace;font-weight:700;line-height:26px;font-size:13px;box-shadow:0 0 12px rgba(77,120,255,.5)}
.step .t{font-size:14px;line-height:1.4;color:#d6def5}
.mcode{font-family:'JetBrains Mono',monospace;font-size:11px;font-weight:700;letter-spacing:.14em;color:var(--blue)}
.mname{font-size:19px;font-weight:700;color:#fff;margin:2px 0 4px}
.diff{color:#ffc94d;font-size:13px;letter-spacing:.12em;text-shadow:0 0 8px rgba(255,201,77,.5)}
.medal{display:inline-block;border-radius:20px;padding:2px 10px;font-size:12px;font-weight:700}
.score{font-family:'Space Grotesk',sans-serif;font-size:60px;font-weight:700;color:#fff;line-height:1;text-shadow:0 0 22px rgba(77,163,255,.45)}
.warnline{font-size:13px;color:#ffcf6b;border:1px solid rgba(255,176,32,.35);background:rgba(255,176,32,.08);border-radius:10px;padding:6px 12px;margin:4px 0}
.legend{font-size:12.5px;color:#93a4c8}
.legend b{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px -1px 10px}
.chip{display:inline-block;font-family:'JetBrains Mono',monospace;font-size:11px;color:#8fb4ff;border:1px solid var(--line);border-radius:6px;padding:1px 7px;margin-right:6px}
.fact{border-left:3px solid var(--violet);padding:6px 12px;background:rgba(139,108,255,.08);border-radius:0 10px 10px 0;font-size:13.5px;color:#d6def5;margin:6px 0}
</style>""", unsafe_allow_html=True)

# Control metadata: label shown to the user and the factor converting the displayed unit to SI
SPEC = {
    "mdot_in": ("Compressor flow [g/s]", 1e-3), "eta_c": ("Compressor efficiency η_c [-]", 1.0),
    "P_max": ("Pressure switch [bar]", 1e5), "V": ("Reservoir volume [m³]", 1.0),
    "P_init": ("Starting pressure [bar]", 1e5), "hA": ("Thermal control hA [W/K]", 1.0),
    "mdot_out": ("Actuator demand [g/s]", 1e-3), "T_amb": ("Cabin temperature [K]", 1.0),
    "t_end": ("Compressor run time, max [s]", 1.0), "P_amb": ("Cabin (inlet) pressure [bar]", 1e5),
}
RANGES = {  # SI: (min, max, default, step)
    "mdot_in": (0.002, 0.06, 0.02, 0.001), "eta_c": (0.50, 0.95, 0.80, 0.01), "P_max": (2e5, 12e5, 10e5, 0.5e5),
    "V": (0.1, 2.0, 0.5, 0.05), "P_init": (0.7e5, 5e5, 1.01325e5, 0.05e5), "hA": (5.0, 60.0, 30.0, 1.0),
    "mdot_out": (0.0, 0.03, 0.005, 0.001), "T_amb": (280.0, 320.0, 300.0, 1.0), "t_end": (30.0, 1200.0, 300.0, 10.0),
    "P_amb": (0.7e5, 1.2e5, 1.01325e5, 0.01e5),
}
PAGES = ["Briefing room", "Missions", "Live ops", "Test stand", "Engineering analysis", "Flight readiness review", "Data book"]
PAGE_NOTE = {"Briefing room": "start here", "Missions": "OPS-1 to OPS-5", "Live ops": "real-time, OPS-6",
             "Test stand": "sandbox", "Engineering analysis": "studies", "Flight readiness review": "validation",
             "Data book": "theory"}

# Game layer: difficulty, medal thresholds (score needed for gold / silver; any pass is bronze)
DIFFICULTY = {"OPS-1": 1, "OPS-2": 2, "OPS-3": 2, "OPS-4": 3, "OPS-5": 3, "OPS-6": 4}
MEDALS = {"OPS-1": (50, 45), "OPS-2": (53, 48), "OPS-3": (40, 35), "OPS-4": (63, 57), "OPS-5": (52, 46), "OPS-6": (90, 75)}
MEDAL_STYLE = {"Gold": ("linear-gradient(90deg,#ffe08a,#f5b83d)", "#3d2a00"), "Silver": ("linear-gradient(90deg,#f1f4fa,#b9c2d3)", "#2a3242"),
               "Bronze": ("linear-gradient(90deg,#f0b98d,#c47a45)", "#3b1c06"), "Not flown": ("rgba(147,164,200,.15)", "#93a4c8"),
               "Failed": ("rgba(255,77,94,.18)", "#ff8f9a")}
MEDAL_ICON = {"Gold": "🥇 ", "Silver": "🥈 ", "Bronze": "🥉 ", "Not flown": "", "Failed": "✕ "}
RANKS = [(0, "Trainee"), (1, "Console operator"), (3, "Flight controller"), (5, "Senior flight controller"), (6, "Flight director")]
ALL_CODES = [m.code for m in MISSIONS] + [LIVE_MISSION.code]


def medal(code, score):
    if score is None:
        return "Not flown"
    if score <= 0:
        return "Failed"
    g, s_ = MEDALS[code]
    return "Gold" if score >= g else ("Silver" if score >= s_ else "Bronze")


def medal_html(code, score):
    name = medal(code, score)
    bg, fg = MEDAL_STYLE[name]
    txt = MEDAL_ICON[name] + (name if score is None or score <= 0 else f"{name} · {score}")
    return f'<span class="medal" style="background:{bg};color:{fg}">{txt}</span>'


def rank():
    best = ss.get("best", {})
    passed = sum(1 for c in ALL_CODES if best.get(c, 0) > 0)
    name = [n for k, n in RANKS if passed >= k][-1]
    return name, passed, sum(best.get(c, 0) for c in ALL_CODES)


def record(code, score):
    ss.setdefault("best", {})
    ss.best[code] = max(ss.best.get(code, 0), score)


def control(name, key, rng=None, container=st):
    """Slider in display units; returns the value in SI."""
    lo, hi, default, step = rng or RANGES[name]
    label, f = SPEC[name]
    return container.slider(label, float(lo / f), float(hi / f), float(default / f), float(step / f), key=key) * f


def show_fig(fig, target=st):
    target.pyplot(fig, clear_figure=True)
    plt.close(fig)


def header(kicker, title, blurb=None):
    st.markdown(f'<p class="kick">{kicker}</p>', unsafe_allow_html=True)
    st.subheader(title)
    if blurb:
        st.caption(blurb)


def readouts(items, target=st):
    """Compact console readout strip: items = [(label, value, state)], state None, "ok" (green) or "warn" (amber)."""
    html = "".join(f'<div class="{w or ""}"><span>{l}</span><b>{v}</b></div>' for l, v, w in items)
    target.markdown(f'<div class="ro">{html}</div>', unsafe_allow_html=True)


def goto(page, mission=None):
    ss.page = page
    if mission:
        ss.mission_sel = mission


LEGEND = ('<div class="legend">Color key:<b style="background:#4da3ff"></b>pressure &amp; compressor'
          '<b style="background:#ff8a3d"></b>reservoir T<b style="background:#ff5c39"></b>discharge T₂'
          '<b style="background:#22d3a6"></b>heat removed<b style="background:#a78bfa"></b>gas mass'
          '<b style="background:#34d27b"></b>nominal<b style="background:#ffb020"></b>caution</div>')


# --------------------------------------------------------------------------
# Results viewer: animation, playback controls, telemetry, energy balance, checks
# --------------------------------------------------------------------------
def show_run(r, ns, P_target=None, T_limit=None, W_max=None):
    n = len(r["t"])
    fk, sk = f"{ns}_frame", f"{ns}_scrub"
    ss.setdefault(fk, n - 1)
    ss.setdefault(sk, n - 1)
    ws = warnings(r)
    if ws:
        st.markdown("".join(f'<div class="warnline">▲ {w}</div>' for w in ws), unsafe_allow_html=True)

    def _pause():
        ss[sk] = ss[fk]

    def _reset():
        ss[fk] = 0
        ss[sk] = 0

    def _scrub():
        ss[fk] = ss[sk]

    c1, c2, c3, c4 = st.columns([1, 1, 1, 5], vertical_alignment="center")
    play = c1.button("▶ Replay", key=f"{ns}_play", use_container_width=True) or ss.pop(f"{ns}_autoplay", False)
    c2.button("⏸ Pause", key=f"{ns}_pause", on_click=_pause, use_container_width=True)
    c3.button("⟲ Rewind", key=f"{ns}_reset", on_click=_reset, use_container_width=True)
    c4.slider("Mission time (drag to scrub)", 0, n - 1, key=sk, on_change=_scrub, label_visibility="collapsed", format="frame %d")
    metrics_ph, schem_ph, chart_ph = st.empty(), st.empty(), st.empty()
    stride = max(1, n // 300)

    def render(i):
        running = i < n - 1 or r["stop_reason"] == "time limit"
        W = r["W_comp_dot"][i] if running else 0.0
        readouts([("MET", mmss(r["t"][i]), None),
                  ("Pressure", f"{r['P'][i] / 1e5:.2f} bar", "ok" if P_target and r['P'][i] >= 0.999 * P_target else None),
                  ("Reservoir T", f"{r['T'][i]:.0f} K", "warn" if T_limit and r['T'][i] > T_limit else None),
                  ("Discharge T₂", f"{r['T2'][i]:.0f} K" if running else "–", None),
                  ("Gas stored", f"{r['m'][i]:.2f} kg", None),
                  ("Compressor", f"{W / 1e3:.2f} kW", "warn" if W_max and W > W_max else None),
                  ("Heat out", f"{r['Q_loss_dot'][i] / 1e3:.2f} kW", None)], metrics_ph)
        show_fig(draw_schematic(r, i), schem_ph)
        j = slice(0, i + 1, stride)
        with chart_ph.container():
            g1, g2 = st.columns(2)
            g1.caption("Reservoir pressure [bar] vs time [s]")
            g1.line_chart(pd.DataFrame({"P [bar]": r["P"][j] / 1e5}, index=r["t"][j]), color="#4da3ff", height=160)
            g2.caption("Temperature [K] vs time [s]")
            g2.line_chart(pd.DataFrame({"Reservoir T": r["T"][j], "Discharge T₂": r["T2"][j]}, index=r["t"][j]),
                          color=["#ff8a3d", "#ff5c39"], height=160)

    if play:
        start = 0 if ss[fk] >= n - 1 else ss[fk]
        for i in list(range(start, n, max(1, n // 70))) + [n - 1]:
            ss[fk] = i
            render(i)
            time.sleep(0.02)
    else:
        render(ss[fk])

    tab1, tab5, tab2, tab3, tab4 = st.tabs(["Telemetry", "SSSF vs transient", "Energy balance", "Conservation", "Data"])
    with tab5:
        p, i = r["params"], ss[fk]
        running = i < n - 1 or r["stop_reason"] == "time limit"
        T2s = compressor(p.P_amb, p.T_amb, r["P"][i], 1.0, p.gas)[0]
        a, b = st.columns([1, 1.4])
        with a:
            st.markdown(f"**Compressor C-1 operating point** at MET {mmss(r['t'][i])} ({'running' if running else 'stopped'})")
            st.dataframe(pd.DataFrame({
                "Quantity": ["Inlet pressure P₁", "Inlet temperature T₁", "Outlet pressure P₂ (= reservoir)", "Pressure ratio P₂/P₁",
                             "Isentropic outlet T₂s", "Actual outlet T₂", "Mass flow ṁ", "Isentropic efficiency η_c",
                             "Specific work w = c_p(T₂ − T₁)", "Power Ẇ = ṁw"],
                "Value": [f"{p.P_amb / 1e5:.3f} bar", f"{p.T_amb:.1f} K", f"{r['P'][i] / 1e5:.3f} bar", f"{max(r['P'][i] / p.P_amb, 1):.2f}",
                          f"{T2s:.1f} K", f"{r['T2'][i]:.1f} K", f"{r['mdot_in'][i] * 1e3:.1f} g/s", f"{p.eta_c:.2f}",
                          f"{p.gas.cp * (r['T2'][i] - p.T_amb) / 1e3:.1f} kJ/kg", f"{(r['W_comp_dot'][i] if running else 0) / 1e3:.2f} kW"]}),
                hide_index=True, use_container_width=True)
        with b:
            st.markdown("**Steady flow vs transient.** The compressor stores nothing: mass in = mass out and its energy "
                        "balance closes at every instant. The reservoir accumulates mass and internal energy, so dm/dt and dU/dt ≠ 0.")
            show_fig(plot_sssf_vs_transient(r, i, figsize=(8, 3.3)))
    with tab1:
        show_fig(plot_histories(r, ss[fk], P_target=P_target, T_limit=T_limit, W_max=W_max))
    with tab2:
        a, b = st.columns([1.4, 1])
        with a:
            show_fig(plot_energy_balance(r))
        tot = totals(r)
        b.markdown(f"**Isothermal charging efficiency η_iso = {100 * min_isothermal_work(r) / max(tot['W_comp'], 1e-9):.1f} %**  \n"
                   f"Compressor energy {tot['W_comp'] / 1e3:.1f} kJ  \nHeat removed {tot['Q_loss'] / 1e3:.1f} kJ  \n"
                   f"Stopped by: {r['stop_reason']}")
    with tab3:
        c = conservation_check(r)
        st.dataframe(pd.DataFrame({"Check": ["Mass balance", "Reservoir energy balance", "Whole-system energy balance", "Ideal-gas law PV = mRT"],
                                   "Relative error": [f"{c[k]:.2e}" for k in ("mass_rel_error", "tank_energy_rel_error", "system_energy_rel_error", "ideal_gas_rel_error")]}),
                     hide_index=True)
    with tab4:
        df = pd.DataFrame({"t [s]": r["t"], "P [bar]": r["P"] / 1e5, "T [K]": r["T"], "T2 [K]": r["T2"], "m [kg]": r["m"],
                           "W_comp [kW]": r["W_comp_dot"] / 1e3, "Q_out [kW]": r["Q_loss_dot"] / 1e3})
        st.dataframe(df.iloc[:: max(1, len(df) // 200)], height=240)
        st.download_button("Download full run (CSV)", df.to_csv(index=False), f"orbit_{ns}.csv", "text/csv")


def new_result(ns, r, autoplay=True):
    """Store a new run; it plays once from the start, then rests on its final state."""
    ss[f"{ns}_result"] = r
    ss[f"{ns}_frame"] = len(r["t"]) - 1
    ss[f"{ns}_scrub"] = len(r["t"]) - 1
    ss[f"{ns}_autoplay"] = autoplay


# --------------------------------------------------------------------------
# Guided tutorial (sidebar)
# --------------------------------------------------------------------------
TUTORIAL = [
    ("Briefing room", "Introduction", "You are a flight controller responsible for the compressor that charges the station's compressed-air reservoir. Use Next and Back to navigate."),
    ("Briefing room", "How you win", "Each mission has requirements (pressure, time, temperature, power). Meet all of them to pass. Your score is how efficiently you did it. Medals: bronze, silver, gold."),
    ("Missions", "Fly your first mission", "OPS-1 is selected. Read the briefing and the pass conditions, set your two controls, then press Launch."),
    ("Missions", "Debrief", "Each requirement shows ● met or ▲ missed. Replay the run, scrub the timeline, and open the tabs to see why."),
    ("Live ops", "Real-time operation", "The clock runs while you operate the system. Valve faults may occur; open the bypass to clear them. OPS-6 is flown here."),
    ("Test stand", "Experiment freely", "Every parameter is unlocked. Use it to develop a strategy before attempting a mission."),
    ("Engineering analysis", "Compare and investigate", "Run two strategies side by side, then the six parameter studies."),
    ("Flight readiness review", "Can we trust the model?", "Exact solution, conservation laws and solver tolerance."),
    ("Data book", "The thermodynamics", "Assumptions and every equation used. This concludes the tour."),
]


def start_tour():
    ss.tut_on, ss.tut_step = True, 0
    ss.page = TUTORIAL[0][0]


def tutorial_sidebar():
    sb = st.sidebar
    if not ss.get("tut_on"):
        sb.button("Guided tour", use_container_width=True, on_click=start_tour)
        return
    k = ss.tut_step
    page, title, text = TUTORIAL[k]
    sb.markdown(f"**Tour {k + 1}/{len(TUTORIAL)}: {title}**")
    sb.info(text)

    def go(d):
        ss.tut_step = max(0, min(len(TUTORIAL) - 1, ss.tut_step + d))
        ss.page = TUTORIAL[ss.tut_step][0]
        if ss.page == "Missions":
            ss.mission_sel = "OPS-1"

    def stop():
        ss.tut_on = False

    b1, b2, b3 = sb.columns(3)
    b1.button("Back", on_click=go, args=(-1,), disabled=k == 0)
    if k < len(TUTORIAL) - 1:
        b2.button("Next", on_click=go, args=(1,))
    b3.button("Close", on_click=stop)


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def requirements(m):
    out = []
    if m.P_target is not None:
        out.append(f"Reach **{m.P_target / 1e5:.0f} bar** within **{m.time_limit:.0f} s**")
    if m.m_target is not None:
        out.append(f"Store **{m.m_target:.1f} kg** within **{m.time_limit:.0f} s** (before the pressure switch trips)")
    if m.T_max is not None:
        out.append(f"Reservoir never above **{m.T_max:.0f} K**")
    if m.W_max is not None:
        out.append(f"Compressor power never above **{m.W_max / 1e3:.1f} kW**")
    return out


def mission_card(code, name, objective, page):
    best = ss.get("best", {}).get(code)
    with st.container(border=True):
        st.markdown(f'<span class="mcode">{code}</span> <span class="diff">{"★" * DIFFICULTY[code]}{"☆" * (4 - DIFFICULTY[code])}</span>'
                    f'<p class="mname">{name}</p>', unsafe_allow_html=True)
        st.markdown(f'<div style="font-size:13.5px;min-height:58px">{objective}</div>', unsafe_allow_html=True)
        a, b = st.columns([1.1, 1], vertical_alignment="center")
        a.markdown(medal_html(code, best), unsafe_allow_html=True)
        b.button("Fly →", key=f"fly_{code}", on_click=goto, args=(page, code if page == "Missions" else None),
                 use_container_width=True, type="primary" if best is None else "secondary")


LESSON = {
    "OPS-1": "Charging fast means little time for heat to leave, so the gas approaches the adiabatic limit (up to k·T_in for an "
             "empty tank). Heat transfer hA(T − T_cabin) is the only way out, which is why fast charging needs strong cooling.",
    "OPS-2": "At a fixed pressure P and volume V, the mass stored is m = PV/(RT). Cooling the gas while charging is literally "
             "how you fit more air under the same pressure switch.",
    "OPS-3": "The reservoir only gains dm/dt = ṁ_in − ṁ_out. The compressor's efficiency η_c sets its discharge temperature T₂, "
             "so a better compressor delivers cooler gas as well as using less power.",
    "OPS-4": "Compressor power Ẇ = ṁ c_p (T₂ − T₁) grows with the pressure ratio, so it peaks at the very end of the charge. "
             "Lowering ṁ or raising η_c are the two ways to stay under a power budget.",
    "OPS-5": "A blocked valve changes ṁ_in suddenly, and the reservoir state (m, U) responds over time: a transient. "
             "The time lost has to be recovered with higher flow, which then needs more cooling.",
}

OBJECTIVE = {
    "OPS-1": "Spacewalk in 90 s: reach 8 bar without exceeding the 450 K reservoir rating.",
    "OPS-2": "Recover 3.5 kg of airlock air before the 10 bar switch trips.",
    "OPS-3": "Charge to 7 bar while the actuators draw 10 g/s the whole time.",
    "OPS-4": "Solar arrays shadowed: reach 6 bar with at most 3.0 kW of compressor power.",
    "OPS-5": "A valve sticks 80 % closed for 60 s. Reach 8 bar within 150 s regardless.",
    "OPS-6": "Real-time: hold 6–7 bar for 2 min while random valve faults occur.",
}


def page_control():
    a, b = st.columns([1.7, 1], gap="medium")
    with a:
        header("BRIEFING ROOM", "Charge the reservoir on time and within its thermal limit")
        st.markdown("Station ORBIT-1's airlock, spacesuit servicing and pneumatic actuators share one compressed-air reservoir. "
                    "Fast charging raises the gas temperature, so each mission balances charging time against the reservoir's 450 K rating.")
        if "home_run" not in ss:
            ss.home_run = run_simulation(TankParams(hA=30, mdot_out=0.004, fault_start=55, fault_end=75, fault_frac=0.7), n_points=601)
        ss.setdefault("home_k", 0)

        def attract():
            r = ss.home_run
            n = len(r["t"])
            k = ss.home_k % 90
            ss.home_k += 1
            i = min(int(k / 75 * (n - 1)), n - 1)
            show_fig(draw_schematic(r, i, anim_t=0.3 * ss.home_k))
        frag = getattr(st, "fragment", None)
        (frag(run_every=0.8)(attract) if frag else attract)()
        st.markdown(LEGEND, unsafe_allow_html=True)
    with b:
        with st.container(border=True):
            st.markdown("#### How to play")
            steps = ["**Pick a mission** from the board below.",
                     "**Read the pass conditions:** pressure, time, temperature, power.",
                     "**Set your controls** and **launch.** Review the animated replay.",
                     "**Meet every requirement** to score. Higher efficiency earns silver and gold."]
            steps = [re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", x) for x in steps]
            st.markdown("".join(f'<div class="step"><div class="n">{i}</div><div class="t">{s_}</div></div>'
                                for i, s_ in enumerate(steps, 1)), unsafe_allow_html=True)
            st.markdown('<div class="fact"><b>Your score</b> is your isothermal charging efficiency: the minimum possible '
                        'work divided by the work you used. Cooler, gentler charging scores higher.</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            c1.button("Fly OPS-1  ▸", type="primary", on_click=goto, args=("Missions", "OPS-1"), use_container_width=True)
            c2.button("Guided tour", use_container_width=True, on_click=start_tour, key="tour_home")

    st.markdown("#### Mission board")
    cols = st.columns(3)
    for k, m in enumerate(MISSIONS):
        with cols[k % 3]:
            mission_card(m.code, m.name, OBJECTIVE[m.code], "Missions")
    with cols[2]:
        mission_card(LIVE_MISSION.code, LIVE_MISSION.name, OBJECTIVE["OPS-6"], "Live ops")

    st.markdown("#### Governing physics")
    e1, e2, e3 = st.columns(3)
    with e1.container(border=True):
        st.markdown('<span class="chip">SSSF</span> **Compressor C-1**  \nNo storage: mass in = mass out. Compression heats the air.',
                    unsafe_allow_html=True)
        st.latex(r"\dot W=\dot m\,c_p\,(T_2-T_1)")
    with e2.container(border=True):
        st.markdown('<span class="chip">TRANSIENT</span> **Reservoir R-1**  \nMass and energy build up. Hot gas fills the tank with less mass.',
                    unsafe_allow_html=True)
        st.latex(r"\frac{dU}{dt}=\dot m_{in}h_2-\dot m_{out}h-\dot Q,\;\;P=\frac{mRT}{V}")
    with e3.container(border=True):
        st.markdown('<span class="chip">HEAT TRANSFER</span> **Thermal control**  \nThe cooling loop removes heat; more hA, cooler gas.',
                    unsafe_allow_html=True)
        st.latex(r"\dot Q=hA\,(T-T_{cabin})")


def page_lab():
    header("TEST STAND", "Sandbox: every parameter unlocked",
           "Work out a strategy here before flying it. The run updates when you press Run test.")
    left, right = st.columns([1, 2.7], gap="medium")
    with left.container(border=True):
        p = TankParams()
        st.markdown("**Compressor C-1**")
        p.mdot_in = control("mdot_in", "fp_md")
        p.eta_c = control("eta_c", "fp_eta")
        p.P_max = control("P_max", "fp_pm")
        st.markdown("**Reservoir R-1**")
        p.V = control("V", "fp_V")
        p.P_init = control("P_init", "fp_pi")
        loop_on = st.toggle("Thermal-control loop", value=False, key="fp_loop")
        p.hA = control("hA", "fp_hA") if loop_on else 5.0
        if not loop_on:
            st.caption("Loop off: passive cooling only (hA = 5 W/K).")
        st.markdown("**Loads and faults**")
        if st.toggle("Actuator valve open", value=False, key="fp_valve"):
            p.mdot_out = control("mdot_out", "fp_mo")
        else:
            p.mdot_out = 0.0
        if st.toggle("Line-valve fault", value=False, key="fp_fault"):
            if st.button("Random fault"):
                rng = np.random.default_rng()
                ss.fp_f0 = float(rng.integers(1, 12) * 5)
                ss.fp_fd = float(rng.integers(2, 12) * 5)
                ss.fp_ff = int(rng.integers(8, 21) * 5)
            f0 = st.slider("Fault starts at [s]", 0.0, 300.0, 30.0, 5.0, key="fp_f0")
            fd = st.slider("Fault lasts [s]", 5.0, 120.0, 40.0, 5.0, key="fp_fd")
            p.fault_start, p.fault_end = f0, f0 + fd
            p.fault_frac = st.slider("Blocked [%]", 10, 100, 80, 5, key="fp_ff") / 100
        with st.expander("Cabin (compressor inlet) and run length"):
            p.P_amb = control("P_amb", "fp_Pa")
            p.T_amb = control("T_amb", "fp_Ta")
            p.t_end = control("t_end", "fp_te")
        p.T_init = p.T_amb
        go = st.button("▶ Run test", type="primary", use_container_width=True)
    with right:
        if p.P_init >= p.P_max:
            st.error("The reservoir already starts at or above the pressure-switch setting.")
        elif go or "fp_result" not in ss:
            new_result("fp", run_simulation(p))
        if "fp_result" in ss:
            show_run(ss["fp_result"], "fp", T_limit=RESERVOIR_T_LIMIT)


def page_ops():
    header("MISSIONS", "Meet every requirement, then maximize efficiency")
    codes = [m.code for m in MISSIONS]
    ss.setdefault("mission_sel", codes[0])
    if ss.mission_sel not in codes:
        ss.mission_sel = codes[0]
    sel = st.radio("Mission", codes, horizontal=True, key="mission_sel", label_visibility="collapsed",
                   format_func=lambda c: f"{c} · {next(m.name for m in MISSIONS if m.code == c)}")
    m = next(mm for mm in MISSIONS if mm.code == sel)
    ns = f"ms_{m.code}"
    g, s_ = MEDALS[m.code]

    a, b = st.columns([1.5, 1], gap="medium")
    with a.container(border=True):
        st.markdown(f'<span class="mcode">{m.code}</span> <span class="diff">{"★" * DIFFICULTY[m.code]}{"☆" * (4 - DIFFICULTY[m.code])}</span>'
                    f'<p class="mname">{m.name}</p>', unsafe_allow_html=True)
        st.markdown(f"**Briefing.** {m.briefing}")
        st.markdown("**Pass conditions**")
        st.markdown("\n".join(f"- {x}" for x in requirements(m)))
        st.markdown(f"**Medals:** any pass = bronze · score ≥ {s_} silver · score ≥ {g} gold. "
                    f"Your best: {medal_html(m.code, ss.get('best', {}).get(m.code))}", unsafe_allow_html=True)
        with st.expander("Hint"):
            st.write(m.hint)
    with b.container(border=True):
        st.markdown("**Your controls**")
        choices = {}
        for k, (lo, hi, d) in m.free.items():
            choices[k] = control(k, f"ms_{m.code}_{k}", (lo, hi, d, RANGES[k][3]))

        def _fixed(k, v):
            name, unit = SPEC[k][0].split(" [")[0], SPEC[k][0].split("[")[1][:-1]
            return f"{name.lower()} {v / SPEC[k][1]:g}" + ("" if unit == "-" else f" {unit}")
        locked = ", ".join(_fixed(k, v) for k, v in m.fixed.items() if k in SPEC)
        if m.fixed.get("fault_start") is not None:
            locked += (f"; line valve {100 * m.fixed['fault_frac']:.0f} % blocked from {m.fixed['fault_start']:.0f} s "
                       f"to {m.fixed['fault_end']:.0f} s")
        st.caption(f"Locked by the mission: {locked}")
        if st.button("Launch mission  ▸", type="primary", use_container_width=True):
            r = run_simulation(m.params(choices))
            new_result(ns, r)
            ss[f"{ns}_eval"] = evaluate(r, m)
            record(m.code, ss[f"{ns}_eval"]["score"])

    if f"{ns}_eval" in ss:
        e = ss[f"{ns}_eval"]
        st.markdown("#### Debrief")
        d1, d2 = st.columns([1, 2.2], gap="medium")
        with d1.container(border=True):
            (st.success if e["passed"] else st.error)(e["message"])
            st.markdown(f'<div class="score">{e["score"]}</div><span style="color:#93a4c8">/ 100</span> &nbsp; '
                        f'{medal_html(m.code, e["score"])}', unsafe_allow_html=True)
            st.caption(f"Score = η_iso: ideal isothermal work ÷ the {e['W_comp_kJ']:.0f} kJ you used. Miss a requirement and it's 0.")
        with d2:
            st.dataframe(pd.DataFrame([{"Requirement": lab, "Result": "● met" if ok else "▲ missed", "Value": val}
                                       for lab, ok, val in e["checks"]]), hide_index=True, use_container_width=True)
            st.markdown(f'<div class="fact"><b>Engineering lesson.</b> {LESSON[m.code]}</div>', unsafe_allow_html=True)
            if not e["passed"]:
                st.info("Suggestion: review the hint, then replay the run and note which readout turns amber first.")
        show_run(ss[f"{ns}_result"], ns, P_target=m.P_target, T_limit=m.T_max, W_max=m.W_max)
    else:
        st.info("Set your controls and press **Launch mission**. The flight replays here with a full debrief.")


def page_telemetry():
    header("ENGINEERING ANALYSIS", "Strategy comparison", "Set up two strategies, run both, and compare them on the same axes.")
    keys = ["mdot_in", "eta_c", "hA", "mdot_out", "P_max"]
    cA, cB = st.columns(2)
    params = []
    for col, tag, hA0 in [(cA, "A", 5.0), (cB, "B", 40.0)]:
        col.markdown(f"#### Strategy {tag}")
        p = TankParams(t_end=1200.0)
        for k in keys:
            lo, hi, d, step = RANGES[k]
            d = hA0 if k == "hA" else (0.0 if k == "mdot_out" else d)
            setattr(p, k, control(k, f"cmp_{tag}_{k}", (lo, hi, d, step), container=col))
        params.append(p)
    if st.button("▶ Run both strategies", type="primary"):
        ss.cmp = [run_simulation(p) for p in params]
    if "cmp" in ss:
        rA, rB = ss.cmp
        show_fig(plot_comparison(rA, rB))

        def summary(r):
            tot = totals(r)
            return {"Charge time [s]": r["t"][-1], "Final pressure [bar]": r["P"][-1] / 1e5, "Peak reservoir T [K]": r["T"].max(),
                    "Gas stored [kg]": r["m"][-1], "Compressor energy [kJ]": tot["W_comp"] / 1e3,
                    "Peak compressor power [kW]": r["W_comp_dot"].max() / 1e3, "Heat to thermal control [kJ]": tot["Q_loss"] / 1e3,
                    "η_iso [%]": 100 * min_isothermal_work(r) / max(tot["W_comp"], 1e-9)}
        df = pd.DataFrame({"Strategy A": summary(rA), "Strategy B": summary(rB)})
        df["B − A"] = df["Strategy B"] - df["Strategy A"]
        st.table(df.style.format("{:.2f}"))

    st.markdown("---")
    header("ENGINEERING ANALYSIS", "Investigations")
    st.write("Six studies, each varying one parameter around the baseline: a 0.5 m³ reservoir charged from cabin "
             "conditions to an 8 bar pressure switch at 20 g/s, η_c = 0.80, passive cooling (hA = 5 W/K).")
    if st.button("▶ Run the six studies"):
        out = []
        bar = st.progress(0.0)
        for i, (name, values, label, scale) in enumerate(STUDIES):
            rows = []
            for v in values:
                p = BASE.copy(**{name: float(v)})
                if name == "T_amb":
                    p.T_init = float(v)
                rows.append(metrics(run_simulation(p, n_points=1001)))
            out.append((label, values * scale, rows))
            bar.progress((i + 1) / len(STUDIES))
        ss.inv = out
    for i, (label, x, rows) in enumerate(ss.get("inv", []), 1):
        ys = {k: np.array([row[k] for row in rows]) for k in COLORS}
        dark = dict(zip(COLORS, [viz.INK2, viz.ORANGE, viz.VIOLET, viz.BLUE]))
        show_fig(plot_sweep(x, ys, dark, label, f"Investigation {i}: effect of {label.split(' [')[0].lower()}"))


def page_validation():
    header("FLIGHT READINESS REVIEW", "Validation: can we trust the model?", "Before anyone flies a mission, the simulator has to prove itself against exact results and conservation laws.")
    st.markdown("#### 1. Exact solution: adiabatic fill at constant inlet temperature")
    st.latex(r"T(m) = \frac{m_0 c_v T_0 + c_p T_{in}(m - m_0)}{m\,c_v}\;\;\xrightarrow{m_0\to 0}\;\; k\,T_{in}")
    pv = TankParams(P_init=100.0, T_init=300.0, fixed_T_in=300.0, hA=0.0, P_max=5e5)
    rv = run_simulation(pv)
    Tex = analytic_adiabatic_fill_T(rv["m"], pv)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(rv["m"], rv["T"], color=viz.ORANGE, label="Simulation")
    ax.plot(rv["m"][::100], Tex[::100], "o", color=viz.INK, ms=5, label="Exact")
    ax.axhline(pv.gas.k * 300, color=viz.INK2, ls="--", lw=1)
    ax.set_xlabel("Gas mass [kg]"); ax.set_ylabel("Reservoir temperature [K]"); ax.legend()
    fig.tight_layout()
    show_fig(fig)
    st.write(f"Maximum deviation: **{np.max(np.abs(rv['T'] - Tex)):.2e} K**")
    st.markdown("#### 2. Conservation of mass and energy")
    cases = {"Baseline": TankParams(), "hA = 30 W/K, actuators 5 g/s": TankParams(hA=30.0, mdot_out=0.005)}
    names = {"mass_rel_error": "Mass balance", "tank_energy_rel_error": "Reservoir energy balance",
             "system_energy_rel_error": "Whole-system energy balance", "ideal_gas_rel_error": "Ideal-gas law PV = mRT"}
    st.table(pd.DataFrame({nm: {names[k]: f"{v:.2e}" for k, v in conservation_check(run_simulation(p)).items()}
                           for nm, p in cases.items()}))
    st.caption("Relative errors. Balances use the trapezoid rule on the saved histories, independent of the solver.")
    st.markdown("#### 3. Solver-tolerance independence (relative change vs rtol = 1e-8)")
    tc = tolerance_check(TankParams(hA=20.0))
    st.table(pd.DataFrame({f"rtol = {k:.0e}": {"Charge time": f"{v[0]:.1e}", "Final T": f"{v[1]:.1e}", "Final P": f"{v[2]:.1e}"} for k, v in tc.items()}))


def page_theory():
    header("DATA BOOK", "The thermodynamics behind ORBIT")
    st.markdown("""
**Assumptions**
1. Air is an ideal gas with constant specific heats (c_p = 1005, R = 287 J/kg·K, k = 1.40).
2. The compressor is a quasi-steady, adiabatic SSSF device drawing cabin air (1 atm, 300 K) and discharging at the reservoir pressure.
3. Kinetic and potential energy changes are negligible.
4. The reservoir is rigid (no boundary work) and well mixed (one P and one T).
5. Thermal control removes heat as Q̇ = hA(T − T_cabin); hA = 5 W/K is passive cooling only.
6. No leaks. Actuators draw their demand while the reservoir is above cabin pressure. A blocked valve reduces the flow reaching the reservoir.
7. Assumed limits: reservoir 450 K, compressor discharge 600 K.
8. The spacecraft scenario is illustrative and pressures are scaled to 2–12 bar; the thermodynamics is the same.
""")
    st.markdown("**Compressor (SSSF)**: first law for steady flow, adiabatic: w_in = h₂ − h₁")
    st.latex(r"T_{2s}=T_1\left(\frac{P_{res}}{P_1}\right)^{(k-1)/k},\quad T_2=T_1+\frac{T_{2s}-T_1}{\eta_c},\quad \dot W_c=\dot m_{in} c_p (T_2-T_1)")
    st.markdown("**Reservoir (transient control volume)**: mass balance and unsteady first law, rigid walls")
    st.latex(r"\frac{dm}{dt}=\dot m_{in}-\dot m_{out},\qquad \frac{dU}{dt}=\dot m_{in} h_2-\dot m_{out} h-hA\,(T-T_{cabin})")
    st.latex(r"U=m c_v T,\qquad P=\frac{mRT}{V}")
    st.markdown("**Compressible vs. incompressible flow.** Air is compressible: its density depends on pressure and "
                "temperature, ρ = P/(RT). Across the compressor ρ rises (on the schematic, ρ₂/ρ₁ grows from about 1 to 3 as the "
                "reservoir fills), so for the same mass flow ṁ = ρAV the gas moves more slowly in the discharge line, which is why "
                "the particles bunch up and slow down after C-1. In the reservoir, m = ρV rises as the tank fills (more molecules "
                "drawn) and the molecules move faster when the gas is hotter (speed ∝ √T). An incompressible liquid "
                "(water, ρ ≈ 1000 kg/m³ at any pressure) behaves differently: a rigid tank already full of liquid cannot accept "
                "more mass, pumping it costs only w = vΔP (no temperature rise), and P = mRT/V does not apply.")
    st.latex(r"\text{gas: } \rho=\frac{P}{RT},\;\; w_c=c_p(T_2-T_1)\qquad\text{liquid: } \rho\approx\text{const},\;\; w_p=v\,\Delta P")
    st.markdown("**Valve faults.** A partly blocked line valve cuts the flow reaching the reservoir to ṁ(1 − f), where f is the "
                "blocked fraction, for the length of the fault. The equations are integrated in pieces across the start and end "
                "of the fault so the solver never steps over the sudden change.")
    st.markdown("**Live console.** The same (m, U) equations are advanced in short steps (0.5 s of real time × the speed "
                "setting), using whatever the controls are at that moment. The pressure switch is detected inside each step.")
    st.markdown("**Scale.** The reservoir is drawn to scale as a capsule (cylinder with hemispherical ends, length = 2.4 × diameter) "
                "sized from the chosen volume: V = (π/4)D²(1.4D) + (π/6)D³.")
    st.markdown("**Numerical method:** SciPy `solve_ivp` (LSODA, rtol = 1e-8) on the states (m, U), with event detection "
                "for the pressure switch and the mass target.")
    st.markdown("**Score benchmark:** minimum (reversible, isothermal) charging work")
    st.latex(r"W_{min}=R\,T_{cabin}\left[m_f\ln\frac{m_f}{m_0}-(m_f-m_0)\right],\qquad \eta_{iso}=\frac{W_{min}}{W_c}")
    st.markdown("**Module map:** `properties.py` fluid properties · `steady_flow.py` steady-flow calculations · `balances.py` "
                "mass and energy balances · `solver.py` numerical solution · `transient.py` transient calculations · "
                "`missions.py` game mechanics (OPS-1 to OPS-6) · `viz.py` visualization and animation (to-scale schematic, molecules, flow) · `app.py` user-interface controls. "
                "Piston-motion and cycle calculations are not part of a Category F system.")

# --------------------------------------------------------------------------
# Live console: the operator is in the loop while the clock runs
# --------------------------------------------------------------------------
TICK = 0.5   # real seconds between live updates


def live_reset(mission: bool):
    p = TankParams()
    m0 = p.P_init * p.V / (p.gas.R * p.T_init)
    ss.lv = {"t": 0.0, "m": m0, "U": m0 * p.gas.u(p.T_init), "frame": 0, "mission": mission, "running": False,
             "switch_off": False, "fault_frac": 0.0, "fault_until": 0.0, "faults": 0, "done": False, "eval": None,
             "h": {"t": [0.0], "P": [p.P_init], "T": [p.T_init], "W": [0.0], "m": [m0], "blocked": [0.0]}}


def live_params():
    """Current controls as TankParams (constant over one step)."""
    lm, mission = LIVE_MISSION, ss.lv["mission"]
    p = TankParams(V=0.5, eta_c=0.80, P_max=1e9 if mission else ss.get("lv_pmax", 10.0) * 1e5)
    p.hA = float(ss.get("lv_hA", 30)) if ss.get("lv_loop", True) else 5.0
    p.mdot_out = (lm.demand if mission else ss.get("lv_dem", 5) * 1e-3) if ss.get("lv_act", mission) else 0.0
    comp_on = ss.get("lv_comp", False) and not ss.lv["switch_off"]
    set_flow = ss.get("lv_flow", 30) * 1e-3 if comp_on else 0.0
    p.mdot_in = set_flow * (1 - ss.lv["fault_frac"])
    return p, set_flow


def live_tick(dt):
    lv, lm = ss.lv, LIVE_MISSION
    rng = np.random.default_rng()
    # valve faults: random onset (about one every 60 s), random length and severity
    if lv["fault_frac"] > 0 and lv["t"] >= lv["fault_until"]:
        lv["fault_frac"] = 0.0
    if ss.get("lv_faults", lv["mission"]) and lv["fault_frac"] == 0 and rng.random() < dt / 60:
        lv["fault_frac"] = float(rng.choice([0.6, 0.8, 1.0]))
        lv["fault_until"] = lv["t"] + float(rng.uniform(15, 40))
        lv["faults"] += 1
    p, _ = live_params()
    m, U, tripped = live_step(lv["m"], lv["U"], dt, p)
    T, P = reservoir_TP(m, U, p)
    if tripped:
        lv["switch_off"] = True                     # pressure switch opens the compressor circuit
    if lv["switch_off"] and P < p.P_max - 1e5:
        lv["switch_off"] = False                    # and closes again 1 bar below the setting
    T2, w = compressor(p.P_amb, p.T_amb, P, p.eta_c, p.gas)
    lv.update(t=lv["t"] + dt, m=m, U=U)
    for k, v in (("t", lv["t"]), ("P", P), ("T", T), ("W", p.mdot_in * w), ("m", m), ("blocked", lv["fault_frac"])):
        lv["h"][k].append(v)
    if lv["mission"] and (lv["t"] >= lm.duration or P > lm.P_abort or T > lm.T_max):
        lv["running"], lv["done"] = False, True
        lv["eval"] = evaluate_live(lv["h"])
        record(lm.code, lv["eval"]["score"])


def live_view():
    lv, lm = ss.lv, LIVE_MISSION
    if lv["running"]:
        live_tick(ss.get("lv_speed", 5) * TICK)
        lv["frame"] += 1
        if lv["done"]:
            st.rerun()          # mission over: stop the clock and refresh the buttons
    p, set_flow = live_params()
    T, P = reservoir_TP(lv["m"], lv["U"], p)
    T2, w = compressor(p.P_amb, p.T_amb, P, p.eta_c, p.gas)
    running = p.mdot_in > 0 or set_flow > 0
    note = "pressure switch open: compressor waits until 1 bar below the setting" if lv["switch_off"] else \
        ("● LIVE" if lv["running"] else "clock paused")
    in_band = lm.P_low <= P <= lm.P_high
    readouts([("MET", mmss(lv["t"]), None),
              ("Pressure", f"{P / 1e5:.2f} bar", ("ok" if in_band else "warn" if P > lm.P_high else None) if lv["mission"] else None),
              ("Reservoir T", f"{T:.0f} K", "warn" if T > RESERVOIR_T_LIMIT - 20 else None),
              ("Discharge T₂", f"{T2:.0f} K" if running else "–", None), ("Gas stored", f"{lv['m']:.2f} kg", None),
              ("Compressor", f"{p.mdot_in * w / 1e3:.2f} kW", None),
              ("Line valve", f"{100 * lv['fault_frac']:.0f} % blocked" if lv["fault_frac"] else "open", "warn" if lv["fault_frac"] else None)])
    show_fig(draw_state({"p": p, "t": lv["t"], "P": P, "T": T, "T2": T2 if running else p.T_amb, "m": lv["m"],
                         "W": p.mdot_in * w, "Q": p.hA * (T - p.T_amb), "mdot_in": p.mdot_in, "mdot_set": set_flow,
                         "mdot_out": p.mdot_out if P > p.P_amb else 0.0, "running": running,
                         "blocked": lv["fault_frac"], "note": note, "anim_t": 0.3 * lv["frame"]}))
    h = lv["h"]
    k = max(1, len(h["t"]) // 400)
    if lv["mission"]:
        t_, P_ = np.array(h["t"]), np.array(h["P"])
        dt_ = np.diff(t_, prepend=t_[0])
        held = float(dt_[(P_ >= lm.P_low) & (P_ <= lm.P_high)].sum())
        st.progress(min(held / lm.hold_required, 1.0), text=f"In the {lm.P_low / 1e5:.0f}–{lm.P_high / 1e5:.0f} bar band: "
                    f"{held:.0f} / {lm.hold_required:.0f} s · mission clock {lv['t']:.0f} / {lm.duration:.0f} s · faults so far: {lv['faults']}")
    g1, g2 = st.columns(2)
    dfP = pd.DataFrame({"P [bar]": np.array(h["P"][::k]) / 1e5}, index=h["t"][::k])
    if lv["mission"]:
        dfP["band low"], dfP["band high"] = lm.P_low / 1e5, lm.P_high / 1e5
        g1.caption("Reservoir pressure [bar] vs time [s] · gray lines: target band")
        g1.line_chart(dfP, color=["#4da3ff", "#58698f", "#58698f"], height=170)
    else:
        g1.caption("Reservoir pressure [bar] vs time [s]")
        g1.line_chart(dfP, color="#4da3ff", height=170)
    g2.caption("Reservoir temperature [K] vs time [s]")
    g2.line_chart(pd.DataFrame({"T [K]": h["T"][::k]}, index=h["t"][::k]), color="#ff8a3d", height=170)
    if lv["done"] and lv["eval"]:
        e = lv["eval"]
        d1, d2 = st.columns([1, 2.2])
        with d1.container(border=True):
            (st.success if e["passed"] else st.error)(e["message"])
            st.markdown(f'<div class="score">{e["score"]}</div><span style="color:#93a4c8">/ 100</span> &nbsp; '
                        f'{medal_html(lm.code, e["score"])}', unsafe_allow_html=True)
        with d2:
            st.dataframe(pd.DataFrame([{"Requirement": lab, "Result": "● met" if ok else "▲ missed", "Value": val}
                                       for lab, ok, val in e["checks"]]), hide_index=True, use_container_width=True)
            st.caption(f"Score = stability: {100 * e['stability']:.0f} % of the time after first reaching the band was spent "
                       f"inside it. Compressor energy {e['energy_kJ']:.0f} kJ. Press Start clock to fly again.")


def page_live():
    header("LIVE OPS", "Operate the system in real time")
    mode = st.radio("Mode", ["Free operation", f"{LIVE_MISSION.code} · {LIVE_MISSION.name}"], horizontal=True, key="lv_mode",
                    label_visibility="collapsed")
    mission = mode != "Free operation"
    if "lv" not in ss or ss.lv["mission"] != mission:
        live_reset(mission)
    lv = ss.lv

    def _start():
        if ss.lv["done"]:
            live_reset(mission)
        ss.lv["running"] = True

    def _pause():
        ss.lv["running"] = False

    def _reset():
        live_reset(mission)

    def _bypass():
        ss.lv["fault_frac"], ss.lv["fault_until"] = 0.0, ss.lv["t"]

    left, right = st.columns([1, 2.7], gap="medium")
    with left:
        with st.container(border=True):
            if mission:
                st.markdown(f"**Briefing.** {LIVE_MISSION.briefing}")
                st.markdown(f"**Pass:** {LIVE_MISSION.hold_required:.0f} s in the 6–7 bar band, never above 8 bar or 450 K. "
                            f"**Score:** stability (gold ≥ {MEDALS['OPS-6'][0]}, silver ≥ {MEDALS['OPS-6'][1]}).")
            else:
                st.markdown("**How it works.** Start the clock, then change anything while it runs. The equations are "
                            "advanced every half second with your current settings.")
            c1, c2 = st.columns(2)
            c1.button("▶ Start", type="primary", on_click=_start, disabled=lv["running"], use_container_width=True)
            c2.button("⏸ Pause", on_click=_pause, disabled=not lv["running"], use_container_width=True)
            c1.button("⟲ Reset", on_click=_reset, use_container_width=True)
            c2.button("Bypass", on_click=_bypass, disabled=lv["fault_frac"] == 0, use_container_width=True,
                      help="Open the bypass to clear a valve fault")
        with st.container(border=True):
            st.markdown("**Console**")
            st.toggle("Compressor C-1 on", value=False, key="lv_comp")
            st.slider("Compressor flow [g/s]", 5, 60, 30, 1, key="lv_flow")
            if not mission:
                st.slider("Pressure switch [bar]", 3.0, 12.0, 10.0, 0.5, key="lv_pmax")
            st.toggle("Thermal-control loop", value=True, key="lv_loop")
            st.slider("Thermal control hA [W/K]", 5, 60, 30, 1, key="lv_hA", disabled=not ss.get("lv_loop", True))
            if mission:
                st.caption(f"Actuators draw {LIVE_MISSION.demand * 1e3:.0f} g/s throughout. Random valve faults are armed.")
            else:
                st.toggle("Actuator valve open", value=False, key="lv_act")
                st.slider("Actuator demand [g/s]", 1, 30, 5, 1, key="lv_dem")
                st.toggle("Random valve faults", value=False, key="lv_faults")
            st.slider("Sim speed [× real time]", 1, 10, 5, 1, key="lv_speed")
    with right:
        fragment = getattr(st, "fragment", None)
        if fragment is None:   # older Streamlit: advance in steps instead
            st.info("Update Streamlit (1.37 or newer) for the continuous live clock. Until then, step the clock by hand.")
            if st.button("Step 10 s"):
                for _ in range(int(10 / TICK)):
                    live_tick(TICK)
                    ss.lv["frame"] += 1
            ss.lv["running"] = False
            live_view()
        else:
            fragment(run_every=TICK if lv["running"] else None)(live_view)()


# --------------------------------------------------------------------------
ss.setdefault("page", PAGES[0])
ss.setdefault("best", {})
hero = st.empty()
sb = st.sidebar
sb.markdown('<div style="font-family:Orbitron,sans-serif;font-weight:900;letter-spacing:.25em;font-size:20px;color:#fff">ORBIT</div>'
            '<div class="kick" style="margin-bottom:6px">FLIGHT CONTROL · STATION 1</div>', unsafe_allow_html=True)
sb.radio("Navigate", PAGES, key="page", format_func=lambda p_: f"{p_}  ·  {PAGE_NOTE[p_]}")
sb.divider()
tutorial_sidebar()
log = sb.empty()


def draw_status():
    """Hero band and mission log, drawn after the page so a new result shows immediately."""
    rk, n_pass, pts = rank()
    hero.markdown(f'<div class="hero"><div class="planet"></div><div class="orbit"></div>'
                  f'<div style="position:relative;z-index:2"><p class="tag">STATION ORBIT-1 · FLIGHT CONTROL TRAINING · AME 310</p><h1>ORBIT</h1>'
                  f'<p class="sub">Charge the station\'s compressed-air reservoir without overheating it. '
                  f'An interactive thermodynamics virtual lab: steady-flow compressor + transient reservoir.</p></div>'
                  f'<div class="rank"><div class="k">YOUR CERTIFICATION</div><div class="v">{rk}</div>'
                  f'<div class="s">{n_pass} / {len(ALL_CODES)} missions passed · {pts} pts</div>'
                  f'<div class="bar"><i style="width:{100 * n_pass / len(ALL_CODES):.0f}%"></i></div></div></div>', unsafe_allow_html=True)
    with log.container():
        st.markdown("**Mission log**")
        st.markdown("".join(f"<div style='margin:3px 0'><span style='font-size:13px;display:inline-block;width:52px'>{c}</span>"
                            f"{medal_html(c, ss.best.get(c))}</div>" for c in ALL_CODES), unsafe_allow_html=True)


draw_status()
{"Briefing room": page_control, "Missions": page_ops, "Live ops": page_live, "Test stand": page_lab,
 "Engineering analysis": page_telemetry, "Flight readiness review": page_validation, "Data book": page_theory}[ss.page]()
draw_status()
