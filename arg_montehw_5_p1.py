import argparse
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

SIGMA_T = 6.652e-29          # Cross section in m^2
N_E = 1e20 * 1e6             # electron density. We are converting from cm^-3 -> m^-3
MFP = 1.0 / (N_E * SIGMA_T)  # mean free path ~150 m


def random_isotropic(rng):
    mu = rng.uniform(-1.0, 1.0)
    phi = rng.uniform(0.0, 2.0 * np.pi)
    s = np.sqrt(1.0 - mu**2)
    return np.array([s * np.cos(phi), s * np.sin(phi), mu])


def trace_photon(rng, L, z0_frac=0.5, max_scatter=100_000):
    """Follow one photon. Returns (path Nx3 array, outcome string).

    z0_frac = 0.5 -> born at the slab centre (the "core"), random direction.
    z0_frac = 0   -> beam entering the back face, moving along +z.
    """
    pos = np.array([0.0, 0.0, z0_frac * L])
    direction = random_isotropic(rng) if z0_frac > 0 else np.array([0.0, 0.0, 1.0])
    path = [pos.copy()]
    for _ in range(max_scatter):
        step = -MFP * np.log(1.0 - rng.random())        # exponential free path
        new = pos + step * direction

        if new[2] < 0.0:                                 # leaves through back face
            t = (0.0 - pos[2]) / (new[2] - pos[2])
            path.append(pos + t * (new - pos))
            return np.array(path), "EXITED BACK (z=0)"
        if new[2] > L:                                   # leaves through front face
            t = (L - pos[2]) / (new[2] - pos[2])
            path.append(pos + t * (new - pos))
            return np.array(path), "EXITED FRONT (z=L)"

        pos = new                                        # interacts inside slab
        path.append(pos.copy())
        direction = random_isotropic(rng)                # isotropic scatter
    return np.array(path), "LOST"


def statistics(L, z0_frac, n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    out = [trace_photon(rng, L, z0_frac)[1] for _ in range(n)]
    return out.count("EXITED FRONT (z=L)") / n, out.count("EXITED BACK (z=0)") / n


def main():
    parser = argparse.ArgumentParser(description = """Generates a Monte Carlo animation of one low-energy photon
random-walking through a slab of free electrons. Because it is low energy, the scattering is isotropic AKA equally likely in any direction. The animation takes a bit of time to load, which is conveyed by a message.""")
    parser.add_argument("--L", type=float, default=1000.0, help="slab thickness in meters")
    parser.add_argument("--z0-frac", type=float, default=0.5,
                    help="start depth as a fraction of L (0.5 = core/centre, 0 = back face)")
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--frames-per-step", type=int, default=8,help="sets the amount of frames per step for the animation")
    parser.add_argument("--no_plot",action="store_true",help='if not true, the plot will be saved')
    parser.add_argument("--out", default="photon_path.gif",help='name of the gif that will be saved after running the code.')
    parser.add_argument("--no-show", action="store_true",help='if not true, the animation will play.')
    args = parser.parse_args()
    if args.no_show:
        matplotlib.use("Agg")

    L = args.L
    tau = L / MFP
    T, R = statistics(L, args.z0_frac)
    print(f"mean free path = {MFP:.1f} m, tau = L/mfp = {tau:.2f}")
    print(f"Statistics (20000 photons): exit front {T:.3f}, exit back {R:.3f}")

    rng = np.random.default_rng(args.seed)
    path, outcome = trace_photon(rng, L, args.z0_frac)
    nseg = len(path) - 1
    print(f"Animated photon: {nseg - 1} scatterings, outcome = {outcome}")

    # Interpolate each segment so the photon moves smoothly
    k = args.frames_per_step
    pts, seg_id = [path[0]], [0]
    for i in range(nseg):
        for f in range(1, k + 1):
            pts.append(path[i] + (path[i + 1] - path[i]) * f / k)
            seg_id.append(i + 1)
    pts, seg_id = np.array(pts), np.array(seg_id)

    # Plot the x-z projection (z = depth into slab)
    fig, ax = plt.subplots(figsize=(7, 7))
    xr = max(np.abs(path[:, 0]).max(), 0.3 * L) * 1.15
    zlo, zhi = min(path[:, 2].min(), 0) - 0.08 * L, max(path[:, 2].max(), L) + 0.08 * L
    ax.set_xlim(-xr, xr)
    ax.set_ylim(zlo, zhi)
    ax.axhspan(0, L, color="tab:blue", alpha=0.12)
    ax.axhline(0, color="k", lw=1)
    ax.axhline(L, color="k", lw=1)
    ax.text(-xr * 0.95, L * 0.5, f"electron slab\nn_e = 1e20 cm$^{{-3}}$\nmfp = {MFP:.0f} m",
            va="center", fontsize=9)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)  -  depth into slab")
    ax.set_aspect("equal")

    (trail,) = ax.plot([], [], "-", color="tab:red", lw=1.2)
    (dot,) = ax.plot([], [], "o", color="gold", mec="k", ms=9, zorder=5)
    (scat,) = ax.plot([], [], "k.", ms=5, zorder=4)
    ax.plot([path[0, 0]], [path[0, 2]], marker="*", color="tab:orange", mec="k",
            ms=14, ls="none", zorder=6, label="start (core)")
    ax.legend(loc="upper right", fontsize=8)
    title = ax.set_title("")

    def update(frame):
        trail.set_data(pts[: frame + 1, 0], pts[: frame + 1, 2])
        dot.set_data([pts[frame, 0]], [pts[frame, 2]])
        n_done = max(seg_id[frame] - 1, 0) if frame < len(pts) - 1 else nseg - 1
        done_idx = np.arange(1, min(seg_id[frame], nseg))  # completed interior scatter points
        if frame == len(pts) - 1:
            done_idx = np.arange(1, nseg)
        scat.set_data(path[done_idx, 0], path[done_idx, 2])
        msg = f"scatterings: {n_done}"
        if frame == len(pts) - 1:
            msg += f"   ->  {outcome}"
        title.set_text(msg)
        return trail, dot, scat, title
    if not args.no_show:
        print("Your animation is loading please wait.")
    # hold the final frame for a moment
    frames = list(range(len(pts))) + [len(pts) - 1] * 20
    anim = FuncAnimation(fig, update, frames=frames, interval=40, blit=False)
    if not args.no_plot:
        anim.save(args.out, writer=PillowWriter(fps=25))
        print(f"saved {args.out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
