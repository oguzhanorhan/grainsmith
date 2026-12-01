#!/usr/bin/env python
"""Synthetic model glass for examples/amorphous (NOT a melt-quenched / MD glass).

A dense random packing of Cu-like atoms in a cubic periodic cell, built with the
protocol of the A3 reference study (benchmarks/A3, ``a3_make_glass.py``) and used
as the amorphous phase of ``cu_amorphous_nanocomposite.yaml``:

  1. Random sequential addition (RSA) of N points, hard core ``d_hc``; RSA jams at
     a packing fraction of about 0.38, so ``d_hc`` is lowered stepwise until all N
     atoms fit (every attempt is printed).
  2. Relaxation with a shifted-force Lennard-Jones pair potential whose minimum sits
     at the Cu nearest-neighbour distance 2.556 A (sigma = 2.556 / 2^(1/6), eps =
     0.35 eV, an ARBITRARY energy scale that only sets the quench): L-BFGS
     de-overlap, 2000 Langevin steps at 2000 K, a linear quench 2000 -> 50 K over
     3000 steps (dt 2 fs, friction 1/100 fs), final L-BFGS minimisation.
  3. Metrics are read back from the CIF as written: shortest pair (all periodic
     images), g(r) first peak (0.02 A bins to L/2, the definition grainsmith uses for
     ``d_ref``), density, plus the provenance (seed, method) which is also written as
     comments at the top of the CIF.

The LJ potential is a model interaction, not a Cu potential: the result is a
disordered, locally dense, aperiodic packing that exercises the amorphous mode, not
a quantitative model of glassy Cu.  Every random draw comes from
``numpy.random.default_rng(SEED)``; the same SEED, N and density give the same CIF
byte for byte (same numpy/scipy/ase versions).

Usage:  python make_synthetic_glass.py [--n 3000] [--seed 20261201] [--out FILE]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

RHO = 0.0847             # atoms/A^3 (FCC Cu: 4 / 3.615^3 = 0.08467)
D_NN_CU = 2.556          # A, FCC Cu nearest-neighbour distance
SIGMA = D_NN_CU / 2 ** (1 / 6)
EPS = 0.35               # eV, arbitrary energy scale
RC = 2.5 * SIGMA
MASS = 63.546            # amu
KB = 8.617333262e-5      # eV/K
T0 = 10.1805057          # fs per sqrt(amu A^2 / eV)
DT_FS, T_HOT, T_COLD = 2.0, 2000.0, 50.0
N_HOT, N_QUENCH = 2000, 3000
GAMMA_FS = 1.0 / 100.0   # Langevin friction, 1/fs
GR_BIN = 0.02            # A, same as constants.AMORPHOUS_GR_BIN_A


def rsa(rng, n, box, d_hc, max_trials):
    pts = np.empty((n, 3))
    m = 0
    trials = 0
    while m < n and trials < max_trials:
        for c in rng.random((4096, 3)) * box:
            trials += 1
            if m:
                dd = pts[:m] - c
                dd -= box * np.round(dd / box)
                if np.min(np.einsum("ij,ij->i", dd, dd)) < d_hc ** 2:
                    continue
            pts[m] = c
            m += 1
            if m == n:
                break
    return pts[:m].copy(), trials


def lj_sf(pos, box):
    """Shifted-force Lennard-Jones energy and forces (periodic cube)."""
    tree = cKDTree(pos % box, boxsize=box)
    pr = tree.query_pairs(RC, output_type="ndarray")
    i, j = pr[:, 0], pr[:, 1]
    d = pos[i] - pos[j]
    d -= box * np.round(d / box)
    r = np.linalg.norm(d, axis=1)
    sr6 = (SIGMA / r) ** 6
    sc6 = (SIGMA / RC) ** 6
    v = 4 * EPS * (sr6 ** 2 - sr6)
    dvdr = 4 * EPS * (-12 * sr6 ** 2 + 6 * sr6) / r
    vc = 4 * EPS * (sc6 ** 2 - sc6)
    dvc = 4 * EPS * (-12 * sc6 ** 2 + 6 * sc6) / RC
    e = np.sum(v - vc - (r - RC) * dvc)
    fv = (-(dvdr - dvc) / r)[:, None] * d
    f = np.zeros_like(pos)
    np.add.at(f, i, fv)
    np.add.at(f, j, -fv)
    return e, f


def minimise(pos, box, maxiter=3000):
    def fun(x):
        e, f = lj_sf(x.reshape(-1, 3), box)
        return e, -f.ravel()

    res = minimize(fun, pos.ravel(), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=maxiter, maxfun=maxiter * 2, gtol=1e-6))
    return res.x.reshape(-1, 3), res.fun


def langevin(pos, box, rng, temps):
    dt = DT_FS / T0
    c1 = np.exp(-GAMMA_FS * T0 * dt)
    v = rng.normal(size=pos.shape) * np.sqrt(KB * temps[0] / MASS)
    _, f = lj_sf(pos, box)
    for T in temps:
        v += 0.5 * dt * f / MASS
        pos = pos + 0.5 * dt * v
        v = c1 * v + np.sqrt((1 - c1 ** 2) * KB * T / MASS) * rng.normal(size=pos.shape)
        pos = pos + 0.5 * dt * v
        _, f = lj_sf(pos, box)
        v += 0.5 * dt * f / MASS
    return pos


def metrics(pos, box):
    """Shortest pair, g(r) first peak (centre of the highest 0.02 A bin), density."""
    n = len(pos)
    tree = cKDTree(pos % box, boxsize=box)
    r_min = float(tree.query(pos % box, k=2)[0][:, 1].min())
    n_bins = int(np.floor(box / 2 / GR_BIN + 1e-9))
    edges = np.arange(n_bins + 1) * GR_BIN
    shell = np.diff(tree.count_neighbors(tree, edges).astype(float))
    vol = 4 * np.pi / 3 * (edges[1:] ** 3 - edges[:-1] ** 3)
    g = shell / (n * (n / box ** 3) * vol)
    r1 = round(float(0.5 * (edges[1:] + edges[:-1])[np.argmax(g)]), 9)
    return dict(r_min=r_min, r1=r1, g_r1=float(g.max()), density=n / box ** 3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=3000, help="number of atoms")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out", default="glass_Cu_synthetic_3000.cif")
    a = ap.parse_args(argv)
    n, seed = a.n, a.seed
    box = (n / RHO) ** (1.0 / 3.0)
    rng = np.random.default_rng(seed)
    t_start = time.time()
    pts = None
    for d_hc in (2.2, 2.1, 2.0, 1.9, 1.8, 1.7):
        p, trials = rsa(rng, n, box, d_hc, max_trials=2_000_000)
        phi = RHO * np.pi / 6 * d_hc ** 3
        print(f"RSA d_hc={d_hc:.2f} A: placed {len(p)}/{n} after {trials} trials "
              f"(packing fraction {phi:.3f})")
        if len(p) == n:
            pts, used = p, d_hc
            break
    if pts is None:
        sys.exit("RSA failed for every hard-core distance")
    pos, _ = minimise(pts, box)
    temps = list(np.full(N_HOT, T_HOT)) + list(np.linspace(T_HOT, T_COLD, N_QUENCH))
    pos = langevin(pos, box, rng, temps)
    pos, e1 = minimise(pos, box, maxiter=5000)
    pos %= box
    print(f"E = {e1 / n:.4f} eV/atom, wall {time.time() - t_start:.0f} s")

    import ase.io
    from ase import Atoms

    out = Path(a.out)
    ase.io.write(str(out), Atoms(["Cu"] * n, positions=pos, cell=[box] * 3, pbc=True),
                 format="cif")
    back = ase.io.read(str(out))
    m = metrics(back.get_positions(wrap=True), float(back.cell[0, 0]))
    header = (
        "# SYNTHETIC MODEL GLASS - not a melt-quenched / MD glass, not a Cu potential\n"
        f"# generator: make_synthetic_glass.py; seed {seed}; N {n}; "
        f"RSA hard core {used:.2f} A -> shifted-force LJ (sigma {SIGMA:.4f} A, "
        f"eps {EPS} eV) L-BFGS + Langevin {T_HOT:.0f} K -> {T_COLD:.0f} K + L-BFGS\n"
        f"# cell edge {box:.6f} A; density {m['density']:.5f} atoms/A^3; "
        f"shortest pair {m['r_min']:.4f} A; g(r) first peak r1 {m['r1']:.2f} A "
        f"(0.02 A bins); g(r1) {m['g_r1']:.2f}\n")
    out.write_text(header + out.read_text())
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    for k, v in m.items():
        print(f"{k}: {v}")
    print(f"cell_edge_A: {box}\nCIF sha256: {sha}")


if __name__ == "__main__":
    main()
