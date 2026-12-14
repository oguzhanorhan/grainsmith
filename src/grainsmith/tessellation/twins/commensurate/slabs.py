"""Slab parents of the commensurate constructions: the twin-related domains (TRDs) of a
commensurate model are slabs ``x0 <= x < x1`` of an orthogonal, fully periodic box.

* ``single_crystal`` and ``film``: ONE slab (the whole box, N = 1);
* ``bicrystal``: TWO slabs along x (two grain boundaries: one in the box, one through the
  periodic wrap, as in periodic bicrystal supercells with two equivalent boundaries).

Conventions (same as the twin engine): ``seeds[i]`` of a slab is the LATTICE ORIGIN ``c``
of its crystal (atom = c + R @ lattice), not a point inside it.

Ownership.  The home windows of the slabs tile the box exactly once.  Every window is
half-open and shifted by a tie tolerance ``tol = OWNS_TIE_TOL * max(L)``:
``[x0 - tol, x1 - tol)`` along x and ``[-tol, L_i - tol)`` along y, z.  The shift keeps an
atomic plane that sits exactly on a face (commensurate lattices do this all the time) inside
one window instead of two or none, independent of floating-point noise of rotated lattices.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from grainsmith.constants import OWNS_TIE_TOL
from grainsmith.tessellation.flat import (
    WALL_NEIGHBOR_ID,
    FlatCell,
    FlatFace,
    FlatTessellation,
    _exact_margin_shell_mask,
)
from grainsmith.tessellation.twins.engine import Envelope, FaceN


@dataclass(frozen=True)
class SlabSpec:
    """One TRD: slab ``x0 <= x < x1`` with lattice ``(R, c)`` (crystal->lab rotation ``R``)."""

    x0: float
    x1: float
    R: np.ndarray
    c: np.ndarray


def _quad(p0, p1, p2, p3) -> np.ndarray:
    return np.array([p0, p1, p2, p3], dtype=np.float64)


def slab_faces(x0: float, x1: float, Ly: float, Lz: float, nbr_x0: int, nbr_x1: int,
               nbr_y: int, nbr_z: int) -> list[FaceN]:
    """The six faces of ``[x0,x1] x [0,Ly] x [0,Lz]`` with outward normals and the id of the
    neighbouring TRD across each face (periodic partner matching happens in the engine).  Every
    polygon winds counter-clockwise about its outward normal."""
    return [
        FaceN(np.array([-1.0, 0, 0]), -x0, _quad([x0, 0, 0], [x0, 0, Lz], [x0, Ly, Lz], [x0, Ly, 0]), nbr_x0),
        FaceN(np.array([1.0, 0, 0]), x1, _quad([x1, 0, 0], [x1, Ly, 0], [x1, Ly, Lz], [x1, 0, Lz]), nbr_x1),
        FaceN(np.array([0, -1.0, 0]), 0.0, _quad([x0, 0, 0], [x1, 0, 0], [x1, 0, Lz], [x0, 0, Lz]), nbr_y),
        FaceN(np.array([0, 1.0, 0]), Ly, _quad([x0, Ly, 0], [x0, Ly, Lz], [x1, Ly, Lz], [x1, Ly, 0]), nbr_y),
        FaceN(np.array([0, 0, -1.0]), 0.0, _quad([x0, 0, 0], [x0, Ly, 0], [x1, Ly, 0], [x1, 0, 0]), nbr_z),
        FaceN(np.array([0, 0, 1.0]), Lz, _quad([x0, 0, Lz], [x1, 0, Lz], [x1, Ly, Lz], [x0, Ly, Lz]), nbr_z),
    ]


def slab_envelopes(slabs: list[SlabSpec], L: np.ndarray) -> list[Envelope]:
    """Engine envelopes of the slabs; slab ``i`` meets slab ``(i +- 1) mod N`` along x (the
    periodic wrap included) and its own periodic image along y and z."""
    N = len(slabs)
    envs = []
    for i, s in enumerate(slabs):
        left, right = (i - 1) % N, (i + 1) % N
        faces = slab_faces(s.x0, s.x1, float(L[1]), float(L[2]), left, right, i, i)
        vol = (s.x1 - s.x0) * float(L[1]) * float(L[2])
        envs.append(Envelope(i, faces, np.asarray(s.c, dtype=np.float64).copy(), vol))
    return envs


class SlabTessellation(FlatTessellation):
    """Parent (TRD-level) tessellation of a commensurate model: ordered slabs along x."""

    def __init__(self, slabs: list[SlabSpec], L: np.ndarray, periodic=(True, True, True)) -> None:  # noqa: D107
        self._L = np.asarray(L, dtype=np.float64).copy()
        self._periodic = list(periodic)
        self._slabs = list(slabs)
        N = len(slabs)
        self._n = N
        self._seeds = np.array([np.asarray(s.c, dtype=np.float64) for s in slabs])
        self._tol = OWNS_TIE_TOL * float(np.max(self._L))
        self._edges = np.array([s.x0 for s in slabs] + [slabs[-1].x1], dtype=np.float64)
        envs = slab_envelopes(slabs, self._L)
        self._cells = []
        adj = set()
        for i, e in enumerate(envs):
            faces = []
            for f in e.faces:
                P = f.poly
                area = float(np.linalg.norm(np.cross(P[1] - P[0], P[3] - P[0])))
                j = f.nbr
                dist = float(np.linalg.norm(self._seeds[j] - self._seeds[i])) if j != i else float(
                    np.max(self._L))
                faces.append(FlatFace(neighbor_id=j, vertices=P.copy(), area=area,
                                      unit_normal=f.n.copy(), seed_distance=dist))
                if j != i:
                    adj.add((min(i, j), max(i, j)))
            verts = np.unique(np.vstack([f.poly for f in e.faces]), axis=0) - self._seeds[i]
            self._cells.append(FlatCell(grain_id=i, vertices=verts, faces=faces, volume=e.volume))
        self._adj = sorted(adj)

    # -- Tessellation interface --------------------------------------------------------
    def owns(self, X: np.ndarray, i: int) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        s, tol, L = self._slabs[i], self._tol, self._L
        return ((X[:, 0] >= s.x0 - tol) & (X[:, 0] < s.x1 - tol)
                & (X[:, 1] >= -tol) & (X[:, 1] < L[1] - tol)
                & (X[:, 2] >= -tol) & (X[:, 2] < L[2] - tol))

    def grain_of(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        x = np.mod(X[:, 0] + self._tol, self._L[0])
        idx = np.searchsorted(self._edges, x, side="right") - 1
        return np.clip(idx, 0, self._n - 1).astype(np.int32)

    def margin(self, X: np.ndarray, i: int) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        center = np.mean(self._cells[i].vertices, axis=0) + self._seeds[i]      # vertex centroid (absolute)
        dx = X - center
        for ax in range(3):
            if self._periodic[ax]:
                dx[:, ax] -= np.round(dx[:, ax] / self._L[ax]) * self._L[ax]
        Xl = center + dx
        margins = np.full(len(X), np.inf, dtype=np.float64)
        for face in self._cells[i].faces:
            if face.neighbor_id == WALL_NEIGHBOR_ID:
                continue
            margins = np.minimum(margins, (face.vertices[0] - Xl) @ face.unit_normal)
        return margins

    def gb_shell_lower_bound(self, pos, grain, cutoff, workers=1):
        return _exact_margin_shell_mask(self, pos, grain, cutoff)

    @property
    def slabs(self) -> list[SlabSpec]:
        return list(self._slabs)
