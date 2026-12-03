"""
Step 1 data generator: a tiny 2D CFD solver for street canyons.

What it simulates
-----------------
A vertical slice through a row of buildings (side view):

      wind  -->   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
                        ___          ______
             ____      |   |  ___   |      |
            |    | ..  |   | |   |..|      |  ..        <- '..' = traffic
     =======|____|=====|___|=|___|==|______|=========== ground

* Air flow:  Lattice Boltzmann Method (D2Q9, BGK collision).
  Instead of solving Navier-Stokes directly, LBM moves "packets" of fluid
  particles between grid cells in 9 directions and lets them collide.
  On average this reproduces Navier-Stokes. It is simple to code and
  handles buildings easily (packets just bounce back off walls).
* Pollution: an advection-diffusion equation, dC/dt + u.grad(C) = D lap(C) + S,
  solved on the same grid. S is traffic emission at street level.
* Output: TIME-AVERAGED wind (u, v) and concentration C, which is what
  planners usually care about (similar in spirit to a RANS result).

Honest limits (this is a learning toy, not a planning tool)
-----------------------------------------------------------
* 2D only; real canyons are 3D.
* Low Reynolds number (~100) for numerical stability; real city flow is
  turbulent (Re ~ 10^6-10^7). Canyon vortices still form, so the
  qualitative physics (trapping of pollution) is right.
* Everything is in "lattice units" (cells and time steps), not metres/seconds.

Run directly to simulate and plot one random case:
    python lbm_solver.py
"""
import time
import numpy as np

# ----------------------------------------------------------------------------
# D2Q9 lattice: 9 velocity directions (rest, 4 axis, 4 diagonal)
# ----------------------------------------------------------------------------
C = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
              [1, 1], [-1, 1], [-1, -1], [1, -1]])
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4, dtype=np.float32)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])  # opposite direction, for bounce-back

NX, NY = 256, 64  # grid: 256 cells along the wind, 64 cells high


def equilibrium(rho, ux, uy):
    """Equilibrium distribution of the 9 packets for given density/velocity."""
    usq = 1.5 * (ux ** 2 + uy ** 2)
    feq = np.empty((9,) + np.shape(rho), dtype=np.float32)
    for i in range(9):
        cu = 3.0 * (C[i, 0] * ux + C[i, 1] * uy)
        feq[i] = W[i] * rho * (1.0 + cu + 0.5 * cu ** 2 - usq)
    return feq


# ----------------------------------------------------------------------------
# Random street-canyon geometry
# ----------------------------------------------------------------------------
def random_case(rng, nx=NX, ny=NY):
    """Create a random row of buildings, traffic sources and wind speed.

    Returns a dict with:
      solid  (nx, ny) bool   - True where there is a building or the ground
      source (nx, ny) float  - emission rate per cell (traffic in streets)
      wind   float           - free-stream wind speed (lattice units)
    """
    solid = np.zeros((nx, ny), dtype=bool)
    solid[:, 0] = True  # ground
    source = np.zeros((nx, ny), dtype=np.float32)

    buildings = []
    x = int(rng.integers(36, 56))  # open fetch upwind of the first building
    while x < nx - 70 and len(buildings) < 6:
        w = int(rng.integers(8, 21))   # building width
        h = int(rng.integers(8, 29))   # building height
        buildings.append((x, x + w, h))
        x += w + int(rng.integers(6, 25))  # street width
    for x0, x1, h in buildings:
        solid[x0:x1, 1:h + 1] = True

    # Traffic: a line source just above the road in every street between buildings
    for (_, a1, _), (b0, _, _) in zip(buildings[:-1], buildings[1:]):
        strength = rng.uniform(0.5, 1.5)  # some streets busier than others
        source[a1 + 1:b0 - 1, 1] = strength * 1e-3

    wind = float(rng.uniform(0.04, 0.10))
    return {"solid": solid, "source": source, "wind": wind,
            "buildings": np.array(buildings, dtype=np.int32)}


# ----------------------------------------------------------------------------
# The solver
# ----------------------------------------------------------------------------
def simulate(solid, source, wind, nu=0.02, diff=0.05,
             n_steps=15000, n_avg=5000, check_every=1000):
    """Run the CFD simulation and return time-averaged fields.

    nu    : kinematic viscosity (lattice units) -> sets Reynolds number
    diff  : pollutant diffusivity (lattice units)
    Returns (u_mean, v_mean, c_mean) each (nx, ny) float32, or None if it blew up.
    """
    nx, ny = solid.shape
    tau = 3.0 * nu + 0.5          # relaxation time from viscosity
    omega = np.float32(1.0 / tau)
    fluid = ~solid
    sx, sy = np.nonzero(solid)    # indices of wall cells (faster than masks)

    # Inlet wind profile: power law, like the lower atmosphere (slow near ground)
    y = np.arange(ny, dtype=np.float32)
    u_in = (wind * (np.maximum(y, 1) / (ny - 1)) ** 0.2).astype(np.float32)
    u_in[0] = 0.0
    feq_in = equilibrium(np.ones(ny, np.float32), u_in, np.zeros(ny, np.float32))
    feq_top = equilibrium(np.float32(1.0), np.float32(wind), np.float32(0.0))

    # Start: whole domain moving with the inlet profile
    ux0 = np.tile(u_in, (nx, 1)) * fluid
    f = equilibrium(np.ones((nx, ny), np.float32), ux0, np.zeros_like(ux0))

    conc = np.zeros((nx, ny), dtype=np.float32)
    acc_u = np.zeros((nx, ny), np.float64)
    acc_v = np.zeros_like(acc_u)
    acc_c = np.zeros_like(acc_u)

    # Helper masks for the pollutant walls (no flux into buildings)
    sol_e = np.roll(solid, -1, 0); sol_w = np.roll(solid, 1, 0)
    sol_n = np.roll(solid, -1, 1); sol_s = np.roll(solid, 1, 1)

    for step in range(n_steps):
        # ---- 1. macroscopic density and velocity
        rho = f.sum(0)
        ux = (f[1] + f[5] + f[8] - f[3] - f[6] - f[7]) / rho
        uy = (f[2] + f[5] + f[6] - f[4] - f[7] - f[8]) / rho
        ux[solid] = 0.0
        uy[solid] = 0.0

        # ---- 2. collision: relax packets toward equilibrium
        feq = equilibrium(rho, ux, uy)
        fout = f - omega * (f - feq)
        # bounce-back at walls: packets reverse direction (no-slip)
        fout[:, sx, sy] = f[OPP[:, None], sx, sy]

        # ---- 3. streaming: packets move one cell in their direction
        for i in range(9):
            f[i] = np.roll(fout[i], shift=(C[i, 0], C[i, 1]), axis=(0, 1))

        # ---- 4. boundaries: inlet (left), outlet (right), sky (top)
        f[:, 0, :] = feq_in
        f[:, -1, :] = f[:, -2, :]
        f[:, :, -1] = feq_top[:, None]

        # ---- 5. pollutant: upwind advection + diffusion + traffic source
        ce = np.roll(conc, -1, 0); cw = np.roll(conc, 1, 0)
        cn = np.roll(conc, -1, 1); cs = np.roll(conc, 1, 1)
        # walls: mirror the cell's own value -> zero flux through walls
        ce = np.where(sol_e, conc, ce); cw = np.where(sol_w, conc, cw)
        cn = np.where(sol_n, conc, cn); cs = np.where(sol_s, conc, cs)
        adv_x = np.where(ux > 0, ux * (conc - cw), ux * (ce - conc))
        adv_y = np.where(uy > 0, uy * (conc - cs), uy * (cn - conc))
        lap = ce + cw + cn + cs - 4.0 * conc
        conc = conc + (-adv_x - adv_y + diff * lap + source)
        conc[solid] = 0.0
        conc[0, :] = 0.0             # clean air comes in from the left
        conc[-1, :] = conc[-2, :]    # pollution leaves on the right
        conc[:, -1] = conc[:, -2]    # and through the top

        # ---- 6. stability check and time averaging
        if step % check_every == 0 and not np.isfinite(rho).all():
            return None
        if step >= n_steps - n_avg:
            acc_u += ux; acc_v += uy; acc_c += conc

    if not (np.isfinite(acc_u).all() and np.isfinite(acc_c).all()):
        return None
    return (
        (acc_u / n_avg).astype(np.float32),
        (acc_v / n_avg).astype(np.float32),
        (acc_c / n_avg).astype(np.float32),
    )


# ----------------------------------------------------------------------------
# Demo: one random case, plotted
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path

    rng = np.random.default_rng(7)
    case = random_case(rng)
    t0 = time.time()
    out = simulate(case["solid"], case["source"], case["wind"])
    dt = time.time() - t0
    if out is None:
        raise SystemExit("Simulation became unstable - try another seed")
    u, v, c = out
    print(f"Simulated one case in {dt:.1f} s  (wind = {case['wind']:.3f})")

    solid = case["solid"]
    speed = np.hypot(u, v)
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), constrained_layout=True)
    im0 = ax[0].imshow(np.ma.masked_where(solid, speed).T, origin="lower", cmap="viridis")
    xs, ys = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    sk = (slice(None, None, 6), slice(None, None, 4))
    ax[0].quiver(xs[sk], ys[sk], u[sk], v[sk], color="white", scale=1.2, width=0.0015)
    ax[0].set_title("Time-averaged wind speed and direction (side view)")
    fig.colorbar(im0, ax=ax[0], label="speed (lattice units)")
    im1 = ax[1].imshow(np.ma.masked_where(solid, c).T, origin="lower", cmap="magma")
    ax[1].set_title("Time-averaged pollutant concentration (traffic in the streets)")
    fig.colorbar(im1, ax=ax[1], label="concentration (relative)")
    for a in ax:
        a.imshow(np.ma.masked_where(~solid, solid).T, origin="lower", cmap="Greys", vmin=0, vmax=1.5)
    out_path = Path(__file__).with_name("demo_single_case.png")
    fig.savefig(out_path, dpi=110)
    print(f"Saved {out_path}")
