"""
Ball bearing orbiting a heavy thin rod (units G = 1).

Rod: line of mass M, length L, centred on the origin, lying along z.
Ball: point mass m in the plane z = 0 (perpendicular to the rod, through its
mid-point), at position (x, y), r = sqrt(x^2 + y^2).

Force on the ball (integrate the pull of each piece of rod, dz, at height z):
    F_r/m = -(G M / L) * Integral_{-L/2}^{L/2}  r dz / (r^2 + z^2)^(3/2)
          = -G M / ( r * sqrt(r^2 + L^2/4) )
(the z-components cancel by symmetry).  Dividing out m and resolving into x, y:
    d2x/dt2 = -G M x / ( r^2 * sqrt(r^2 + L^2/4) )
    d2y/dt2 = -G M y / ( r^2 * sqrt(r^2 + L^2/4) )

Four first-order equations for the state (x, y, vx, vy):
    dx/dt  = vx
    dy/dt  = vy
    dvx/dt = -G M x / ( r^2 * sqrt(r^2 + L^2/4) )
    dvy/dt = -G M y / ( r^2 * sqrt(r^2 + L^2/4) )

Far away (r >> L) this tends to G M / r^2, the usual inverse-square law; close
in (r << L) it tends to 2 G M / (L r), a 1/r force.  Neither is a pure 1/r^2
law, so the orbit is not a closed ellipse: it precesses.

Examples:
    python rod_orbit.py
    python rod_orbit.py --rtol 1e-3 --atol 1e-6        (loose: watch the energy drift grow)
    python rod_orbit.py --method RK45 --rtol 1e-8 --atol 1e-10 --no-show
"""
import argparse

import numpy as np
from scipy.integrate import solve_ivp

G = 1.0
M = 10.0
L = 2.0


def parse_args():
    ap = argparse.ArgumentParser(description="Orbit of a ball bearing around a thin rod (G = 1, M = 10, L = 2).")
    ap.add_argument("--rtol", type=float, default=1e-11,
                    help="relative tolerance of the ODE solver (default: 1e-11)")
    ap.add_argument("--atol", type=float, default=1e-12,
                    help="absolute tolerance of the ODE solver (default: 1e-12)")
    ap.add_argument("--method", default="DOP853",
                    choices=["RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"],
                    help="solve_ivp method (default: DOP853, an 8th-order Runge-Kutta)")
    ap.add_argument("--t-end", type=float, default=10.0, help="end time (default: 10)")
    ap.add_argument("--out", default="rod_orbit.png", help="output image file (default: rod_orbit.png)")
    ap.add_argument("--no-show", action="store_true", help="save the figure but do not open a window")
    return ap.parse_args()


def rhs(t, state):
    """Right-hand side of the four first-order equations."""
    x, y, vx, vy = state
    r2 = x * x + y * y
    factor = -G * M / (r2 * np.sqrt(r2 + 0.25 * L * L))
    return [vx, vy, factor * x, factor * y]


def main():
    args = parse_args()

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # initial conditions: (x, y) = (1, 0), velocity (0, +1)
    state0 = [1.0, 0.0, 0.0, 1.0]

    sol = solve_ivp(rhs, (0.0, args.t_end), state0, method=args.method,
                    rtol=args.rtol, atol=args.atol, dense_output=True)
    if not sol.success:
        raise SystemExit(f"solver failed: {sol.message}")
    print(f"method = {args.method}, rtol = {args.rtol:g}, atol = {args.atol:g}")
    print(f"solver steps taken: {len(sol.t) - 1},  right-hand-side evaluations: {sol.nfev}")

    # evaluate the solution on a fine, evenly spaced time grid for a smooth curve
    t = np.linspace(0.0, args.t_end, 20001)
    x, y, vx, vy = sol.sol(t)

    # ---- sanity checks: energy and angular momentum must be conserved ----
    r = np.hypot(x, y)
    potential = -(2 * G * M / L) * np.arcsinh(L / (2 * r))   # rod potential per unit m
    energy = 0.5 * (vx**2 + vy**2) + potential
    ang_mom = x * vy - y * vx
    print(f"closest approach to rod: r_min = {r.min():.4f},  furthest: r_max = {r.max():.4f}")
    print(f"energy drift          : {abs(energy - energy[0]).max():.2e}  (E0 = {energy[0]:.4f})")
    print(f"angular momentum drift: {abs(ang_mom - ang_mom[0]).max():.2e}  (Lz0 = {ang_mom[0]:.4f})")

    # ---- plot y against x ----
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot(x, y, lw=1.2, color="tab:blue", label="ball bearing")
    ax.plot(x[0], y[0], "o", color="tab:green", label="start (1, 0)")
    ax.plot(x[-1], y[-1], "s", color="tab:red", label=f"t = {args.t_end:g}")
    ax.plot(0, 0, "k+", ms=12, mew=2, label="rod (end-on view)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Orbit around a rod  (M={M:g}, L={L:g}, G=1, t = 0 to {args.t_end:g})")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=140)
    print(f"saved {args.out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
