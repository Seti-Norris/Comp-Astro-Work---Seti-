"""
Radial eigenvalues omega^2 of a Schwarzschild black hole with a cosmic-string perturbation, found by
contour integration (Cauchy's residue theorem) with the TRAPEZOID RULE.

    -d^2 psi/dr*^2 + V(r) psi = E psi ,   E = omega^2 ,   psi = 0 at both ends
    dr*/dr = 1/(1 - 2M/r)
    V(r)   = (1 - 2M/r) l(l+1)/r^2 + lam * [ r^2/2 - (Es^2/2)/(1 - 2M/r) ]      (lam = 0: no string)

Units: lengths in solar masses (G = c = M_sun = 1), hbar = 1.

Numerical methods are tagged in comments:
    [RUNGE-KUTTA]        ODE integration (DOP853, 8th-order explicit Runge-Kutta)
    [CENTRAL DIFFERENCE] derivative check (optional, --check)
    [TRAPEZOID RULE]     numerical evaluation of the contour integrals

Example:  python eigen_contour_trapezoid.py --mass 10 --delta 0.1 --lams 1e-7 5e-10 --out eigenvalues.png
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------- physics
def potential(x, lam, P):
    """V(r) with x = r - 2M (using x avoids subtracting nearly equal numbers close to the horizon)."""
    r = x + 2 * P["M"]
    f = x / r                                            # f = 1 - 2M/r
    return f * P["ell"] * (P["ell"] + 1) / r**2 + lam * (0.5 * r**2 - P["es2h"] / f)


def shoot(E, lam, P, rtol=1e-11):
    """F(E) = psi(r_max; E) and its derivative dF/dE, for a (possibly complex) E.

    Start at the inner wall with psi = 0, psi' = 1 and integrate outwards. psi(r_max) = 0 only when E is an
    eigenvalue, so the eigenvalues are the zeros of F. Solutions of a linear ODE depend analytically on E, so
    F is an analytic function of the complex variable E. That is what lets us use complex analysis below.
    State y = [psi, psi', dpsi/dE, dpsi'/dE, x]; the 3rd and 4th entries obey the ODE differentiated in E."""
    M = P["M"]

    def rhs(s, y):
        x = y[4].real
        VE = potential(x, lam, P) - E
        return [y[1], VE * y[0], y[3], VE * y[2] - y[0], x / (x + 2 * M)]

    y0 = np.array([0, 1, 0, 0, P["x0"]], dtype=complex)
    # [RUNGE-KUTTA] adaptive 8th-order Dormand-Prince method, complex-valued state
    sol = solve_ivp(rhs, [P["s0"], P["s1"]], y0, method="DOP853", rtol=rtol, atol=1e-14)
    return sol.y[0, -1], sol.y[2, -1]


# ----------------------------------------------------------------- finding approximate locations
def real_axis_brackets(lam, P, E_lo, E_hi, dE):
    """F is real for real E; a sign change between two neighbouring E values means a zero lies between them.
    This only tells us roughly where each eigenvalue is, so we know where to draw the contours."""
    Es = np.arange(E_lo, E_hi, dE)
    F = np.array([shoot(E, lam, P)[0].real for E in Es])
    idx = np.where(np.sign(F[:-1]) != np.sign(F[1:]))[0]
    return [(Es[i], Es[i + 1]) for i in idx]


# ------------------------------------------------------------------------ contour integration
def contour_moments(center, radius, lam, P, points):
    """Return p0 = (1/2 pi i) oint F'/F dE  and  p1 = (1/2 pi i) oint E F'/F dE  over a circle in the E-plane.

    Cauchy's residue theorem: if F has a simple zero at E_k inside the circle, then F'/F has a simple pole there
    with residue 1, and E F'/F has residue E_k. So p0 = number of zeros inside, p1 = sum of the zeros inside.

    Put E = c + R e^{i theta}, so dE = i R e^{i theta} d(theta) and the loop becomes an integral over theta
    from 0 to 2 pi.
    [TRAPEZOID RULE] for a smooth periodic integrand on [0, 2 pi]:  integral ~ (2 pi / N) * sum of g(theta_j),
    with N equally spaced points theta_j = 2 pi j / N. All weights are equal, and the 2 pi, i and 1/(2 pi i)
    factors combine so that  p0 = (1/N) sum R e^{i theta_j} F'/F  ."""
    theta = 2 * np.pi * np.arange(points) / points       # [TRAPEZOID RULE] equally spaced points, no endpoint repeated
    E = center + radius * np.exp(1j * theta)             # points on the circle
    p0 = p1 = 0j
    for Ek, th in zip(E, theta):
        F, dF = shoot(Ek, lam, P)
        g = radius * np.exp(1j * th) * dF / F            # (dE/(i d theta)) * F'/F
        p0 += g                                          # [TRAPEZOID RULE] equal weights
        p1 += Ek * g
    return p0 / points, p1 / points


def run_case(job):
    """All levels for one value of lam. Returns (omega^2 values, worst |N - 1|, worst |Im E|)."""
    lam, P, args = job
    br = real_axis_brackets(lam, P, args.emin / P["M"]**2, args.emax / P["M"]**2, args.de / P["M"]**2)
    if len(br) < args.nlevels:
        raise RuntimeError(f"lam={lam}: found only {len(br)} levels below emax; increase --emax")
    br = br[:args.nlevels]
    centers = np.array([0.5 * (a + b) for a, b in br])
    gaps = np.diff(centers)                              # distance to neighbouring levels
    left = np.concatenate([[gaps[0]], gaps]); right = np.concatenate([gaps, [gaps[-1]]])
    radii = 0.4 * np.minimum(left, right)                # circle small enough to contain exactly one zero
    out = [contour_moments(c, R, lam, P, args.points) for c, R in zip(centers, radii)]
    p0 = np.array([o[0] for o in out]); p1 = np.array([o[1] for o in out])
    E = p1 / p0                                          # one zero inside:  E_k = p1 / p0
    return E.real, np.max(np.abs(p0 - 1)), np.max(np.abs(E.imag))


# ---------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mass", type=float, default=10.0, help="black hole mass M in solar masses (default 10)")
    ap.add_argument("--ell", type=int, default=2, help="angular momentum number l (default 2)")
    ap.add_argument("--es", type=float, default=3.0, help="string energy Es in units of M (default 3)")
    ap.add_argument("--delta", type=float, default=0.1, help="inner wall at r = 2M(1+delta) (default 0.1)")
    ap.add_argument("--rmax", type=float, default=100.0, help="outer wall in units of M (default 100)")
    ap.add_argument("--lams", type=float, nargs="+", default=[1e-7, 5e-10],
                    help="string strengths lambda to compare with the unperturbed case")
    ap.add_argument("--nlevels", type=int, default=26, help="number of levels n = 0..nlevels-1 (default 26)")
    ap.add_argument("--points", type=int, default=64, help="equally spaced trapezoid points per circle (default 64)")
    ap.add_argument("--emin", type=float, default=-0.1, help="scan start, in units of 1/M^2 (default -0.1)")
    ap.add_argument("--emax", type=float, default=3.0, help="scan end, in units of 1/M^2 (default 3)")
    ap.add_argument("--de", type=float, default=1e-3, help="scan step, in units of 1/M^2 (default 1e-3)")
    ap.add_argument("--workers", type=int, default=2, help="parallel processes (default 2)")
    ap.add_argument("--check", action="store_true", help="check dF/dE against a central difference and exit")
    ap.add_argument("--out", default="eigenvalues_vs_overtone_trapezoid.png", help="output figure")
    args = ap.parse_args()

    M = args.mass
    x0 = 2 * M * args.delta
    rs = lambda x: x + 2 * M + 2 * M * np.log(x / (2 * M))          # tortoise coordinate r*(x)
    P = dict(M=M, ell=args.ell, es2h=(args.es * M) ** 2 / 2, x0=x0, s0=rs(x0), s1=rs(args.rmax * M - 2 * M))

    if args.check:
        E, lam, h = 2e-3 / (M / 10) ** 2, args.lams[0], 1e-7
        # [CENTRAL DIFFERENCE]  dF/dE ~ [F(E+h) - F(E-h)] / (2h)
        fd = (shoot(E + h, lam, P)[0] - shoot(E - h, lam, P)[0]) / (2 * h)
        print("central difference:", fd, "  sensitivity equation:", shoot(E, lam, P)[1])
        return

    cases = [("No string", 0.0)] + [(f"$\\lambda={l:g}$", l) for l in args.lams]
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(run_case, [(lam, P, args) for _, lam in cases]))

    n = np.arange(args.nlevels)
    markers = ["o", "s", "^", "D", "v"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for i, ((label, lam), (E, dN, dIm)) in enumerate(zip(cases, results)):
        print(f"{label:>22}: omega^2(n=0) = {E[0]:.4e}  omega^2(n={n[-1]}) = {E[-1]:.4e}   "
              f"max|N-1| = {dN:.1e}  max|Im E| = {dIm:.1e}")
        ax.plot(n, E, marker=markers[i % 5], ms=5, lw=1.2, label=label, mfc="none" if i else None)
    ax.set_xlabel("radial overtone n (number of nodes)")
    ax.set_ylabel(r"$\omega^2$  (units $1/M_\odot^2$)")
    ax.set_title(rf"$M={M:g}M_\odot$, $\ell={args.ell}$, $E_s={args.es:g}M$, walls at $2M(1+{args.delta:g})$ and ${args.rmax:g}M$",
                 fontsize=10)
    ax.grid(alpha=.25); ax.legend(frameon=False)
    plt.tight_layout(); plt.savefig(args.out, dpi=160)
    plt.show()
    print("saved", args.out)


if __name__ == "__main__":
    main()
