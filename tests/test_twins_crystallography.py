"""Crystallography of the coherent twin: mirror orientation, exact CSL, 3-D registry, s_min."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from grainsmith.tessellation.twins import crystallography as xtal
from grainsmith.tessellation.twins.engine import mirror_separation, mirror_side

A = 3.615
FCC = xtal.Fcc(A)


def lattice_points(R, c, extent=18.0, basis=xtal.BASIS_FCC):
    n = int(extent / A) + 2
    g = np.arange(-n, n + 1)
    T = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    F = (T[:, None, :] + basis[None]).reshape(-1, 3)
    X = c + (R @ (A * F).T).T
    return X


def twin_pair(R, c, v_idx, m, u):
    """(R_T, c_T) of the twin across the plane at (m+1/2) d111 with mirror parity u."""
    v = xtal.VARIANTS[v_idx]
    n = R @ v
    return R @ xtal.rot180(v), c + 2 * (m + u) * FCC.d111 * n, n


def rand_R(seed):
    from scipy.spatial.transform import Rotation
    return Rotation.random(random_state=seed).as_matrix()


def test_exact_sigma9_angle_is_acos_7_over_9():
    assert xtal.exact_csl_angle("9") == pytest.approx(math.degrees(math.acos(7 / 9)), abs=1e-12)
    assert xtal.exact_csl_angle("3") == pytest.approx(60.0, abs=1e-12)
    # the table angle (2 decimals) differs by 4e-3 deg: far above the strict tolerance
    assert abs(38.94 - xtal.exact_csl_angle("9")) > 1e3 * xtal.STRICT_DEG


@pytest.mark.parametrize("k", range(4))
def test_twin_orientation_is_strict_sigma3_about_111(k):
    R = rand_R(k)
    Rt, _, _ = twin_pair(R, np.zeros(3), k, 0, 0)
    s3, s9, ident = xtal.pair_flags(R[None], Rt[None])
    assert s3[0] and not s9[0] and not ident[0]
    code, dis = xtal.classifier().classify(R[None], Rt[None], keys=["3"], exact=True)
    assert xtal.KEYS[code[0]] == "3" and dis[0] == pytest.approx(60.0, abs=1e-9)
    # twin of the twin about the SAME variant is the parent orientation again (identity)
    Rtt, _, _ = twin_pair(Rt, np.zeros(3), k, 0, 0)
    assert xtal.pair_flags(R[None], Rtt[None])[2][0]


def test_two_different_variants_give_strict_sigma9():
    R = rand_R(5)
    R1 = R @ xtal.rot180(xtal.VARIANTS[0])
    R2 = R1 @ xtal.rot180(xtal.VARIANTS[1])
    s3, s9, ident = xtal.pair_flags(R[None], R2[None])
    assert s9[0] and not s3[0] and not ident[0]


@pytest.mark.parametrize("u", [0, 1])
def test_coherent_twin_lattice_is_atomically_perfect(u):
    """Mirror through a layer: no pair closer than d_nn across the plane (0 overlaps), and every
    atom of the two layers adjacent to the plane has the 12 neighbours of a close-packed site."""
    R, c = rand_R(1), np.array([0.7, -0.3, 1.1])
    Rt, ct, n = twin_pair(R, c, 2, 1, u)
    q = n @ c + 1.5 * FCC.d111                       # plane at (m + 1/2) d111, m = 1
    X, T = lattice_points(R, c), lattice_points(Rt, ct)
    X = X[X @ n <= q]
    T = T[T @ n > q]
    def sel(P):
        return P[np.abs(P @ n - q) < 4.0]
    Xs, Ts = sel(X), sel(T)
    tree = cKDTree(Ts)
    dmin = tree.query(Xs)[0].min()
    assert dmin >= FCC.d_nn - 1e-9
    both = np.vstack([Xs, Ts])
    tb = cKDTree(both)
    inplane = both - np.outer(both @ n, n) - (c - (c @ n) * n)
    near = both[(np.abs(both @ n - q) < 0.6 * FCC.d111)
                & (np.linalg.norm(inplane, axis=1) < 10.0)]     # two layers next to the plane, away from the finite-patch edge
    cn = np.array([len(tb.query_ball_point(p, 1.2 * FCC.d_nn)) - 1 for p in near])
    assert (cn == 12).all()


def test_registry_3d_detects_in_plane_offset_that_the_1d_test_misses():
    R, c = rand_R(2), np.zeros(3)
    Rt, ct, n = twin_pair(R, c, 0, 0, 0)
    q = n @ c + 0.5 * FCC.d111
    assert mirror_side(FCC, R, c, Rt, ct, n, q) != 0
    # in-plane offset by a half face-diagonal of the cell: plane position unchanged (the 1-D
    # layer test passes) but the lattice is no longer the mirror image
    e1 = np.cross(n, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    ct_bad = ct + 0.5 * A * e1
    assert abs((q - n @ ct_bad) / FCC.d111 - 0.5 - round((q - n @ ct_bad) / FCC.d111 - 0.5)) < 1e-9
    assert mirror_side(FCC, R, c, Rt, ct_bad, n, q) == 0
    X, T = lattice_points(R, c), lattice_points(Rt, ct_bad)
    X, T = X[X @ n <= q], T[T @ n > q]
    d = cKDTree(T[np.abs(T @ n - q) < 4]).query(X[np.abs(X @ n - q) < 4])[0].min()
    assert d < FCC.d_nn - 1e-3                                   # not a perfect twin: closer than d_nn


def test_mirror_separation_s_below_three_is_isf_or_esf():
    # lamella of n cut-plane layers: s = n + u2 - u1; n = 3 with (u1, u2) = (1, 0) gives s = 2 (ESF)
    assert mirror_separation([0, 3], (1, 0)) == 2
    assert mirror_separation([0, 3], (0, 0)) == 3
    assert mirror_separation([0, 3], (0, 1)) == 4
    assert mirror_separation([0, 4], (1, 0)) == 3
