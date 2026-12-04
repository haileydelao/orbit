# ORBIT: Spacecraft Pneumatic & Thermal Management
AME 310 · Interactive Thermodynamics Virtual Laboratory · Category F (SSSF device + transient system)

A steady-flow **compressor** charges a spacecraft's rigid gas **reservoir** (a transient control volume),
while a **thermal-control loop** removes heat. Every mission trades time, energy and temperature.

## Run it
```
pip install -r requirements.txt
streamlit run app.py          # the application (Streamlit 1.37+ for the live clock)
python validation.py          # validation report for the report
python investigations.py      # six parameter studies -> ./figures/
```

## Share it with a link (free)
1. Put this folder in a public GitHub repository.
2. Go to share.streamlit.io, sign in with GitHub, and choose **Create app**.
3. Pick the repository, branch `main`, main file `app.py`, then **Deploy**.
You get a link like `https://orbit-yourname.streamlit.app`.

## Module map (handout Section 5)
| Required module | File |
|---|---|
| Fluid property calculations | `properties.py` |
| Steady-flow calculations | `steady_flow.py` (compressor) |
| Mass and energy balances | `balances.py` |
| Numerical solution methods | `solver.py` (SciPy `solve_ivp`, LSODA, terminal events) |
| Transient calculations | `transient.py` (reservoir model, `run_simulation`) |
| Thermodynamic calculations / validation | `validation.py` |
| Game mechanics and mission management | `missions.py` |
| Visualization and animation | `viz.py` |
| User-interface controls | `app.py` (no physics) |
| Piston-motion, cycle calculations | Not part of a Category F system |

The model is separate from the interface: `app.py` only calls `run_simulation`, `evaluate`, and the `viz` functions.

## App sections (the game)
The player is a flight controller in training on station ORBIT-1. Pass missions to earn medals
(bronze = pass, silver, gold) and climb the certification ranks: Trainee → Console operator →
Flight controller → Senior flight controller → Flight director.
- **Briefing room:** the scenario, how to play, the mission board, the engineering in 30 seconds, guided tour.
- **Missions:** OPS-1 EVA prep, OPS-2 Recover the airlock air, OPS-3 Actuators running, OPS-4 Power budget,
  OPS-5 Valve anomaly. Briefing, pass conditions, your controls, launch, debrief. Score = isothermal charging efficiency.
- **Live ops:** real-time operation with the operator in the loop; random valve faults and a bypass.
  OPS-6 Hold the line: keep 6–7 bar for 2 minutes; score = stability.
- **Test stand:** sandbox with every parameter unlocked, including a line-valve fault.
- **Engineering analysis:** two-strategy comparison and six investigations.
- **Flight readiness review (validation)** and **Data book (theory).**

## Schematic
Reservoir drawn to scale (capsule, length 2.4 × diameter, 1 m scale bar). Molecules in the tank: count follows the
density, motion follows √T. Discharge line: density ρ₂ vs inlet ρ₁ (compressible flow), particles bunch up and slow down
after compression. The line valve turns red with its blocked percentage during a fault.
- **Telemetry analysis:** two-strategy comparison and six investigations.
- **Validation (flight readiness review)** and **Theory (engineering data book).**

## Color system
Blue = pressure and compressor · orange = reservoir temperature · red-brown = compressor discharge ·
teal = heat removed by thermal control · violet = gas mass · green/amber = status (nominal/caution).

## Reference results (baseline: 0.5 m³, 20 g/s, η_c 0.80, hA 5 W/K, 10 bar switch)
Charge time 121.54 s · final 577.0 K · compressor energy 488.5 kJ · η_iso 44.2 %.
Validation: exact adiabatic-fill solution matched to ~1e-13 K; mass and energy conserved to ~1e-8.
Mission check: OPS-1 (40 g/s, hA 60) scores 51 · OPS-2 (12 g/s, hA 40) 55 · OPS-3 (35 g/s, hA 40, η_c 0.90) 42 ·
OPS-4 (10 g/s, η_c 0.90, hA 40) 66. Each mission fails at its default settings.
