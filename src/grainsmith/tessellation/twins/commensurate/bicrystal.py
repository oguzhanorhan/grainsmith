"""Symmetric-tilt <001> bicrystal geometry: exact CSL periods and the periodic box rule.

Construction (intent).  The two grains are mirror images through the boundary plane
``(h k 0)``: grain 1 has the parent orientation, grain 2 is grain 1 rotated by 180 degrees
about the boundary normal ``E_x = (h, k, 0)``; for a centrosymmetric lattice that equals
the mirror image.  The misorientation angle about [001] is ``2 atan2(k, h)`` (the disorientation is
the smallest equivalent angle, e.g. 36.87 deg for (2 1 0) whose rotation angle is 53.13 deg) and
``Sigma = (h^2 + k^2) / 2`` if ``h + k`` is even, ``h^2 + k^2`` otherwise.

Periodic box rule.  The box axes are ``x = E_x`` (boundary normal), ``y = E_y = (-k, h, 0)``
and ``z = E_z = (0, 0, 1)`` (crystal frame of grain 1).  A periodic bicrystal needs the
LATERAL box vectors ``L_y e_y`` and ``L_z e_z`` to be vectors of the coincidence-site
lattice (they must lie in both lattices, otherwise each grain meets its own lateral image
through a rigid translation: the self-join defect, misfit != 0).  The length along x is
free: each grain only has to be a whole number of lattice periods along ``E_x`` so that the
two boundaries produced by the periodic wrap are crystallographically identical in
orientation.  All box vectors are derived here, never typed by the user.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction as Fr

import numpy as np
from scipy.spatial import cKDTree

from grainsmith.tessellation.twins.commensurate import lattice as lat

_DEFAULT_VARIANTS: range = range(4)


@dataclass(frozen=True)
class TiltSpec:
    """Symmetric tilt boundary ``(h k 0)`` about [001] (axes in the grain-1 crystal frame)."""

    h: int
    k: int
    sigma: int
    theta_deg: float          # misorientation angle 2 atan2(k, h) (not necessarily the disorientation)
    Ex: tuple[int, int, int]  # boundary normal
    Ey: tuple[int, int, int]
    Ez: tuple[int, int, int]
    Q2: np.ndarray            # grain-2 lattice map in the grain-1 frame (Fractions, 180 deg about Ex)


def tilt_spec(h: int, k: int) -> TiltSpec:
    """Symmetric tilt boundary ``(h k 0)`` with ``h > k > 0`` coprime."""
    if not (isinstance(h, int) and isinstance(k, int) and h > k > 0 and math.gcd(h, k) == 1):
        raise ValueError(f"boundary plane (h k 0) needs integers h > k > 0 with gcd 1, got ({h}, {k})")
    n2 = h * h + k * k
    Q2 = np.empty((3, 3), dtype=object)
    Ex = (h, k, 0)
    for i in range(3):
        for j in range(3):
            Q2[i, j] = Fr(2 * Ex[i] * Ex[j], n2) - Fr(int(i == j))
    sigma = n2 // 2 if (h + k) % 2 == 0 else n2
    return TiltSpec(h=h, k=k, sigma=sigma, theta_deg=2.0 * math.degrees(math.atan2(k, h)),
                    Ex=Ex, Ey=(-k, h, 0), Ez=(0, 0, 1), Q2=Q2)


def rotations(spec: TiltSpec) -> tuple[np.ndarray, np.ndarray]:
    """Crystal->lab rotations ``(R1, R2)``; lab x/y/z = ``E_x/E_y/E_z`` of grain 1.

    ``R`` follows the grainsmith convention ``atom = c + R @ (a * lattice point)``: its ROWS
    are the lab axes expressed in the crystal frame."""
    R1 = np.array([np.array(e, dtype=float) / np.linalg.norm(e) for e in (spec.Ex, spec.Ey, spec.Ez)])
    R2 = np.diag([1.0, -1.0, -1.0]) @ R1
    return R1, R2


def inverse_maps(spec: TiltSpec, G: int = 0, variants=_DEFAULT_VARIANTS) -> list:
    """``Q^-1`` of every lattice that must contain the lateral box vectors: grain 1, grain 2
    and (G >= 1) all their twin-domain lattices of generation <= G (mirror sequences in each
    grain's own crystal frame).  ``G = 0`` is the plain bicrystal (coincidence-site lattice).

    The ``G >= 1`` set is the sufficient 'lattice rule' (box vectors in every domain lattice,
    index 3^G); the plane-family construction needs only the weaker image-period condition
    (see :mod:`families`)."""
    out = [lat.identity3(), lat.transpose(spec.Q2)]
    for seq in lat.sequences(G, variants):
        Q = lat.seq_matrix(seq)
        out.append(lat.transpose(Q))
        out.append(lat.transpose(spec.Q2.dot(Q)))
    return out


def lateral_base_multiples(spec: TiltSpec, G: int = 0) -> tuple[Fr, Fr]:
    """Smallest rational multiples (of ``E_y``, ``E_z`` in a/2 units) that lie in every lattice."""
    maps = inverse_maps(spec, G)
    return (lat.min_multiple_along(list(spec.Ey), maps),
            lat.min_multiple_along(list(spec.Ez), maps))


def vec_len_A(E, lam, a: float) -> float:
    """Length (A) of ``lam * E`` with ``E`` in a/2 units."""
    return float(lam) * float(np.linalg.norm(np.array(E, dtype=float))) * a / 2.0


def x_period_A(spec: TiltSpec, a: float) -> float:
    """Lattice period of grain 1 (and grain 2: ``Q2 E_x = E_x``) along the boundary normal."""
    lam = lat.min_multiple_along(list(spec.Ex), [lat.identity3()])
    return vec_len_A(spec.Ex, lam, a)


# ---------------------------------------------------------------------------------------
# Rigid-body translation of grain 2
# ---------------------------------------------------------------------------------------
def fill_slab(R: np.ndarray, c: np.ndarray, a: float, x0: float, x1: float, Ly: float,
              Lz: float, tol: float, basis: np.ndarray) -> np.ndarray:
    """Atoms of the lattice ``(R, c)`` inside ``[x0 - tol, x1 - tol) x [-tol, Ly - tol) x
    [-tol, Lz - tol)``: the SAME half-open window convention as ``SlabTessellation.owns``
    (a plane of atoms exactly on a face is claimed by exactly one side)."""
    lo = np.array([x0, 0.0, 0.0]) - tol
    hi = np.array([x1, Ly, Lz]) - tol
    corners = np.array(list(itertools.product(*zip(lo, hi, strict=True))))
    crys = (corners - c) @ R / a
    ilo = np.floor(crys.min(axis=0)).astype(int) - 1
    ihi = np.ceil(crys.max(axis=0)).astype(int) + 1
    g = np.stack(np.meshgrid(*[np.arange(ilo[i], ihi[i] + 1) for i in range(3)],
                             indexing="ij"), axis=-1).reshape(-1, 3)
    pts = ((g[:, None, :] + basis[None]).reshape(-1, 3)) * a
    X = c + pts @ R.T
    ok = np.all((X >= lo) & (X < hi), axis=1)
    return X[ok]


def scan_translation(R1, R2, a, w1, w2, Ly, Lz, cutoff, tol, basis, steps=8):
    """Deterministic rigid translation of grain 2 minimising the number of atom pairs closer
    than ``cutoff`` across the two grain boundaries (grid of ``steps^3`` points of grain 2's
    conventional cell, lattice-2 fractional coordinates, first minimum in C order wins).

    Returns ``(t_lab, (u, v, w), n_pairs, n_atoms)``.  This is a geometric criterion (fewest
    overlaps), NOT an energy minimisation; the choice is recorded in the run report."""
    L = np.array([w1 + w2, Ly, Lz])
    ideal = 4.0 * float(np.prod(L)) / a ** 3
    atoms1 = fill_slab(R1, np.zeros(3), a, 0.0, w1, Ly, Lz, tol, basis)
    grid = np.arange(steps) / steps
    best = None
    band = cutoff * 1.0001
    # only atoms within one cutoff of a grain boundary (x = w1, x = L = 0) can overlap
    xb = np.array([w1, L[0]])
    near1 = atoms1[(np.abs(atoms1[:, 0] - w1) < band) | (np.abs(atoms1[:, 0] - 0.0) < band)
                   | (np.abs(atoms1[:, 0] - L[0]) < band)]
    for u, v, w in itertools.product(grid, grid, grid):
        t = R2 @ (a * np.array([u, v, w]))
        atoms2 = fill_slab(R2, t, a, w1, L[0], Ly, Lz, tol, basis)
        n_at = len(atoms1) + len(atoms2)
        near2 = atoms2[(np.abs(atoms2[:, 0] - w1) < band) | (np.abs(atoms2[:, 0] - L[0]) < band)]
        pos = np.vstack([near1, near2])
        pos = np.mod(pos, L)
        pos[pos >= L] = 0.0
        lab = np.r_[np.zeros(len(near1), int), np.ones(len(near2), int)]
        pr = cKDTree(pos, boxsize=L).query_pairs(cutoff, output_type="ndarray")
        n_pairs = int(np.count_nonzero(lab[pr[:, 0]] != lab[pr[:, 1]])) if len(pr) else 0
        key = (n_pairs, abs(n_at - ideal))
        if best is None or key < best[0]:
            best = (key, t.copy(), (float(u), float(v), float(w)), n_at)
    del xb
    assert best is not None, "translation scan grid has steps >= 1"
    return best[1], best[2], best[0][0], best[3]
