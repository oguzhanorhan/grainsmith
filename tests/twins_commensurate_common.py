"""Shared helpers of the commensurate-mode tests (independent of the generator code).

* ``raw`` builds a minimal commensurate config;
* ``min_pbc_distance`` is the independent gate check (``cKDTree(boxsize=L)`` on wrapped atoms);
* ``cna`` is a plain common-neighbour analysis (cutoff 1.2 d_nn: 12 neighbours; fcc = 12 x
  (4,2,1); hcp = 6 x (4,2,1) + 6 x (4,2,2)) used for the stacking-fault check: a coherent twin
  plane is exactly ONE hcp layer, an intrinsic/extrinsic stacking fault is two.
"""
from __future__ import annotations

import copy

import numpy as np
from scipy.spatial import cKDTree

A_CU = 3.615
D_NN = A_CU / np.sqrt(2.0)
D111 = A_CU / np.sqrt(3.0)
CUT = 0.85 * D_NN

BASE = {
    "meta": {"title": "commensurate test", "verbose": 0},
    "seed": {"mode": "fixed", "value": 20261130},
    "box": {"periodic": [True, True, True]},
    "grains": {"number": 1},
    "crystal": {"space_group": {"number": 225}, "lattice": {"a": A_CU},
                "wyckoff_sites": [{"element": "Cu", "coords": [0, 0, 0], "letter": "a"}]},
    "boundaries": {"geometry": "flat",
                   "overlap_removal": {"enabled": True, "cutoff": "0.85*d_nn",
                                       "policy": "delete_shallower"}},
    "analysis": {"gb_character": True, "csl": True},
    "output": {"directory": "./unused"},
}


def raw(tmp_path, comm: dict, seed: int = 20261130, twins: dict | None = None) -> dict:
    """Raw config dict of a commensurate run (grains.number is the optional cross-check)."""
    r = copy.deepcopy(BASE)
    r["seed"] = {"mode": "fixed", "value": seed}
    r["grains"] = {"number": {"single_crystal": 1, "film": 1, "bicrystal": 2}[comm["kind"]]}
    r["twins"] = {"mode": "commensurate", "commensurate": comm, **(twins or {})}
    r["output"] = {"directory": str(tmp_path / "out"),
                   "lammps": {"filename": "model.lmp", "atom_style": "atomic"}}
    return r


def min_pbc_distance(pos: np.ndarray, L) -> float:
    """Independent minimum interatomic distance of an orthogonal periodic box."""
    L = np.asarray(L, dtype=float)
    w = np.mod(pos, L)
    w[w >= L] = 0.0
    d, _ = cKDTree(w, boxsize=L).query(w, k=2)
    return float(d[:, 1].min())


def cna(pos: np.ndarray, L, d_nn: float = D_NN) -> np.ndarray:
    """0 other, 1 fcc, 2 hcp (common-neighbour signatures, cutoff 1.2 d_nn, periodic)."""
    L = np.asarray(L, dtype=float)
    w = np.mod(pos, L)
    w[w >= L] = 0.0
    tree = cKDTree(w, boxsize=L)
    nbl = tree.query_ball_point(w, 1.2 * d_nn)
    n = len(w)
    nb = np.full((n, 12), -1, dtype=np.int64)
    cnt = np.array([len(x) - 1 for x in nbl])
    for i in np.where(cnt == 12)[0]:
        nb[i] = [j for j in nbl[i] if j != i]
    out = np.zeros(n, dtype=np.int8)
    for i in np.where(cnt == 12)[0]:
        n421 = n422 = 0
        ok = True
        for j in nb[i]:
            if cnt[j] != 12:
                ok = False
                break
            common = [k for k in nb[j] if k in nb[i]]
            if len(common) != 4:
                ok = False
                break
            bonds = [(x, y) for ii, x in enumerate(common) for y in common[ii + 1:] if y in nb[x]]
            if len(bonds) != 2:
                ok = False
                break
            if len(set(bonds[0]) & set(bonds[1])) == 0:
                n421 += 1
            else:
                n422 += 1
        if ok and n421 == 12:
            out[i] = 1
        elif ok and n421 == 6 and n422 == 6:
            out[i] = 2
    return out


def hcp_layers_z(pos: np.ndarray, L, z_axis=2, tol=1e-3) -> np.ndarray:
    """Sorted distinct coordinates (A, along the box axis) of the hcp atoms of a film."""
    c = cna(pos, L)
    z = np.mod(pos[c == 2, z_axis], np.asarray(L, dtype=float)[z_axis])
    if len(z) == 0:
        return np.zeros(0)
    z = np.sort(z)
    cl = [z[0]]
    for v in z[1:]:
        if v - cl[-1] > tol:
            cl.append(v)
    return np.array(cl)
