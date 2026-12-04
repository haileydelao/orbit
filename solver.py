"""
solver.py -- Numerical solution methods.

SciPy solve_ivp with LSODA, which switches automatically between a non-stiff
(Adams) and a stiff (BDF) method. Terminal events stop the integration the
instant the pressure switch trips or a mass target is reached; dense output
lets the solution be sampled at any time without re-integrating.

Discontinuities (a valve blocking or clearing) are handled by integrating each
smooth piece separately and restarting the solver exactly at the breakpoint,
instead of letting the step-size control stumble across the jump.
"""

import numpy as np
from scipy.integrate import solve_ivp


def terminal_event(fun):
    """Mark a function g(t, y) as a terminal event triggered when g rises through zero."""
    def ev(t, y, *args):
        return fun(t, y)
    ev.terminal, ev.direction = True, 1
    return ev


def integrate(rhs, y0, t_end, args=(), events=(), rtol=1e-8, atol=1e-8, n_points=2001, breakpoints=()):
    """Integrate dy/dt = rhs(t, y, *args) from 0 to t_end (or the first terminal event).

    Returns (t, Y, which_event, side):
        t      sample times; every breakpoint appears twice (left and right of the jump)
        Y      states, one row per state variable
        which  index of the event that stopped the run, or None
        side   -1 / +1 marks the left / right copy of a breakpoint, 0 otherwise
    """
    cuts = [b for b in sorted(set(breakpoints)) if 0.0 < b < t_end]
    edges = [0.0] + cuts + [t_end]
    pieces, y, which = [], np.asarray(y0, float), None
    for a, b in zip(edges[:-1], edges[1:]):
        sol = solve_ivp(rhs, (a, b), y, args=args, method="LSODA", rtol=rtol, atol=atol,
                        events=list(events) or None, dense_output=True)
        if not sol.success:
            raise RuntimeError(f"Solver failed: {sol.message}")
        pieces.append((a, sol.t[-1], sol.sol))
        y = sol.y[:, -1]
        if sol.status == 1:
            which = next(i for i, te in enumerate(sol.t_events) if len(te))
            break
    t_stop = pieces[-1][1]

    grid = list(np.linspace(0.0, t_stop, n_points))
    marks = [c for c in cuts if c < t_stop]
    t_all, side = [], []
    for tt in sorted(set(grid) | set(marks)):
        if tt in marks:
            t_all += [tt, tt]; side += [-1, 1]
        else:
            t_all.append(tt); side.append(0)
    t_all = np.array(t_all)

    def evaluate(tt, s):
        for a, b, f in pieces:
            if (a <= tt < b) or (tt == b and (s == -1 or b == t_stop)) or (tt == a and s == 1):
                return f(tt)
        return pieces[-1][2](min(tt, t_stop))
    Y = np.array([evaluate(tt, s) for tt, s in zip(t_all, side)]).T
    return t_all, Y, which, np.array(side)


def advance(rhs, y0, dt, args=(), events=(), rtol=1e-8, atol=1e-8):
    """Advance the state by dt (used by the live console). Returns (y_end, t_reached, event_index)."""
    sol = solve_ivp(rhs, (0.0, dt), np.asarray(y0, float), args=args, method="LSODA",
                    rtol=rtol, atol=atol, events=list(events) or None)
    if not sol.success:
        raise RuntimeError(f"Solver failed: {sol.message}")
    which = None
    if sol.status == 1:
        which = next(i for i, te in enumerate(sol.t_events) if len(te))
    return sol.y[:, -1], float(sol.t[-1]), which
