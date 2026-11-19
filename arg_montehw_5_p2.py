"""
Photon escape time from the Sun: Monte Carlo random walk with a variable
mean free path.

--------------------
* Electron density      n_e(r) = 2.5e26 * exp(-r / (0.096 Rsun))   [cm^-3]
  valid out to 0.9 Rsun; beyond that we assume NO further scatterings.
* Thomson cross-section sigma_T = 6.652e-25 cm^2, so the local mean free path
  is l(r) = 1 / (n_e(r) * sigma_T).
* Escape time  t = s / c   (r and s are tracked separately: r is where the
  photon is, s is how far it has actually travelled).
* Generates 2 plots: radius vs. time, # of photons vs. escape time 
* Displays a message to wait for the plots to show up
Why there is a --mfp-scale option
---------------------------------
In the real Sun l is ~0.006 cm at the centre and ~71 cm at 0.9 Rsun, so one
photon needs ~1e24 scatterings.  That cannot be stepped through on any computer.
But l is always far smaller than the density scale height H = 0.096 Rsun
= 6.7e9 cm, so the walk is diffusive, and in a diffusive walk the time spent
scales as 1/l.  So we simulate a walk with LONGER steps and correct the time:

    * simulated mean free path   l_sim(r) = min( f * l(r),  cap * H )
      (f = --mfp-scale; the cap keeps l_sim << H everywhere, so the scaled walk
      is still diffusive even near the surface where f*l would exceed H)
    * a step of length x drawn with l_sim stands in for (l_sim/l)^2 true steps
      and costs true time  (l_sim/l) * x / c
    * the final straight-line flight from 0.9 Rsun to the surface is not scaled.

Check the scaling yourself by changing --mfp-scale and --cap: the mean escape
time should not move (beyond the statistical error).  f = 1 with no cap would
be the literal Sun (do not try it: ~1e24 steps).

"""

import argparse
import math
import random
import time

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# ---- constants (cgs) ----
C = 2.998e10               # speed of light, cm/s
R_SUN = 6.957e10           # cm
SIGMA_T = 6.652e-25        # Thomson cross-section, cm^2
N_CORE = 2.5e26            # electron density scale, cm^-3
H = 0.096 * R_SUN          # density scale height, cm
R_CUT = 0.9 * R_SUN        # beyond this: no more scatterings
YEAR = 3.156e7             # s


def electron_density(r):
    """n_e(r) in cm^-3 (fit valid for r <= 0.9 Rsun)."""
    return N_CORE * math.exp(-r / H)


def mean_free_path(r):
    """Local Thomson mean free path in cm."""
    return 1.0 / (electron_density(r) * SIGMA_T)


def escape_photon(rng, mfp_scale=1.0, cap_frac=float("inf"), record_every=0):
    """Random-walk one photon from the core to 0.9 Rsun, then out to the surface.

    Returns (t_escape_s, n_steps_run, n_true_scatterings_equiv, track)
    t_escape_s is the escape time of the TRUE Sun.  track is a list of
    (true_time_so_far_s, r_cm) samples if record_every > 0 (else empty).
    """
    r = 0.0                       # distance from the Sun's centre
    s_true = 0.0                  # true-Sun-equivalent path length travelled, s
    n = 0
    n_equiv = 0.0
    track = []
    log = math.log
    sqrt = math.sqrt
    exp = math.exp
    rand = rng.random
    uniform = rng.uniform
    l0 = 1.0 / (N_CORE * SIGMA_T)                 # true mean free path at r = 0
    l_cap = cap_frac * H

    while r < R_CUT:
        l_true = l0 * exp(r / H)                  # l(r) = 1 / (n_e(r) sigma_T)
        l = mfp_scale * l_true
        if l > l_cap:
            l = l_cap
        w = l / l_true                            # how much longer our steps are
        x = -l * log(1.0 - rand())                # exponential free path, scale l
        if x <= 0.0:
            continue
        cos_t = uniform(-1.0, 1.0)                # angle to the outward radial
        # law of cosines, written so a tiny step on a huge r keeps its precision
        r += (x * x + 2.0 * r * x * cos_t) / (sqrt(r * r + x * x + 2.0 * r * x * cos_t) + r)
        s_true += w * x                           # path length, rescaled to the true Sun
        n += 1
        n_equiv += w * w
        if record_every and n % record_every == 0:
            track.append((s_true / C, r))

    # No more scatterings beyond 0.9 Rsun: one straight line out to the surface
    # (this part is NOT scaled -- it really is the true distance).
    if r < R_SUN:
        cos_t = rng.uniform(-1.0, 1.0)
        d_final = -r * cos_t + math.sqrt(R_SUN**2 - r * r * (1.0 - cos_t * cos_t))
    else:
        d_final = 0.0
    t_escape = (s_true + d_final) / C
    if record_every:
        track.append((t_escape, min(r + d_final, R_SUN)))
    return t_escape, n, n_equiv, track


def expected_time():
    """Analytic expectation (diffusion limit) for the walk defined above.

    For this recipe (step length drawn from l at the START of each step) the
    mean time satisfies  D T'' + (2D/r) T' = -1, D = l c / 3, T(0.9 Rsun) = 0:
        T(0) = int_0^Rc  (3/c) (1/r^2) int_0^r r'^2 / l(r') dr'  dr
    This is what the simulation should converge to (it checks the code).
    Also returned: the 'transport' value  int_0^Rc r / (l c) dr  you get from
    the usual photon-diffusion equation, which differs by an O(1) factor.
    """
    r = np.linspace(1e-6 * H, R_CUT, 400_001)
    inv_l = N_CORE * SIGMA_T * np.exp(-r / H)                 # 1/l(r)
    cumsum = np.concatenate(([0.0], np.cumsum(0.5 * (r[1:]**2 * inv_l[1:] + r[:-1]**2 * inv_l[:-1])
                                           * np.diff(r))))
    recipe = np.trapezoid(3.0 / C * cumsum / r**2, r)
    transport = np.trapezoid(r * inv_l / C, r)
    return recipe, transport


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-photons", type=int, default=300)
    ap.add_argument("--mfp-scale", type=float, default=1e9,
                    help="multiply every mean free path by this (time is scaled back); 1 = literal Sun (impossible)")
    ap.add_argument("--cap", type=float, default=0.05,
                    help="largest simulated step scale, in units of the scale height H (keeps the walk diffusive)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--record-every", type=int, default=500,
                    help="store r every this many scatterings for the example track")
    ap.add_argument("--out", default="sun_escape.png")
    ap.add_argument("--no-show", action="store_true",help='if not true, the plots will be displayed.')
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    if not args.no_show:
        print("Your plots and calculations are loading, please wait.")

    f = args.mfp_scale
    print(f"n_e(0) = {electron_density(0):.2e} cm^-3   mfp(0) = {mean_free_path(0):.4f} cm   "
          f"mfp(0.9 Rsun) = {mean_free_path(R_CUT):.4f} cm")
    print(f"scale height H = {H:.2e} cm; simulated mfp = min({f:.0e} * mfp, {args.cap} H = {args.cap * H:.2e} cm)")

    times, nscat, nsteps = [], [], []
    track = []
    t0 = time.time()
    for i in range(args.n_photons):
        rng = random.Random(args.seed * 1_000_003 + i)
        t, n, n_eq, tr = escape_photon(rng, f, args.cap, record_every=args.record_every if i == 0 else 0)
        times.append(t)
        nsteps.append(n)
        nscat.append(n_eq)
        if i == 0:
            track = tr
    times = np.array(times)
    nscat = np.array(nscat, dtype=float)
    wall = time.time() - t0

    mean_t = times.mean()
    err = times.std(ddof=1) / math.sqrt(len(times))
    e_recipe, e_transport = expected_time()
    print(f"\n{args.n_photons} photons in {wall:.1f} s wall time")
    print(f"escape time:  mean = {mean_t:.3e} s = {mean_t / YEAR:,.0f} yr   (+/- {err / YEAR:,.0f} yr)")
    print(f"              median = {np.median(times) / YEAR:,.0f} yr,  "
          f"5-95% range = {np.percentile(times, 5) / YEAR:,.0f} - {np.percentile(times, 95) / YEAR:,.0f} yr")
    print(f"simulated steps per photon: {np.mean(nsteps):.2e}   "
          f"equivalent true-Sun scatterings per photon: ~{nscat.mean():.2e}")
    print(f"free-flight crossing time R/c = {R_SUN / C:.1f} s")
    print(f"diffusion expectation for this recipe:       {e_recipe / YEAR:,.0f} yr")
    print(f"standard photon-diffusion (transport) value: {e_transport / YEAR:,.0f} yr")

    # ---- plots ----

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    tr = np.array(track)
    a1.plot(tr[:, 0] / YEAR, tr[:, 1] / R_SUN, lw=0.9)
    a1.axhline(0.9, color="gray", ls="--", lw=0.8)
    a1.text(0.02, 0.91, "0.9 Rsun (no more scatterings)", transform=a1.get_yaxis_transform(), fontsize=8)
    a1.set_xlabel("time since emission (yr)")
    a1.set_ylabel("r / Rsun")
    a1.set_title("One photon's radius vs time")

    a2.hist(times / YEAR, bins=30, color="tab:blue", alpha=0.75)
    a2.axvline(mean_t / YEAR, color="k", label=f"simulated mean {mean_t / YEAR:,.0f} yr")
    a2.axvline(e_recipe / YEAR, color="tab:red", ls="--", label=f"diffusion expectation {e_recipe / YEAR:,.0f} yr")
    a2.set_xlabel("escape time (yr)")
    a2.set_ylabel("photons")
    a2.set_title(f"{args.n_photons} photons (mfp scaled by {f:.0e}, time rescaled)")
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()