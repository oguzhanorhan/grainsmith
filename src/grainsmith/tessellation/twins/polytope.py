"""Exact convex-polytope kernels for the coherent-twin construction.

Why exact polytopes.  For a convex TRD envelope (flat Voronoi / power cell) every twin
piece is a convex polytope: the envelope clipped by the {111} planes of the binary space
partition.  Areas of grain-boundary patches are then sums of exact polygon areas, so the
stop rule "coherent Sigma3 area / total boundary area = target" is evaluated without
discretisation error, and the bookkeeping closes to round-off (sum of the contact areas
of a piece == its surface area; checked against ``scipy.spatial.ConvexHull`` in the tests).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull

EPS_GEOM: float = 1.0e-9
"""Angstrom; polygon-side tolerance when splitting/cleaning polygons."""


def poly_area(P: np.ndarray | None) -> float:
    """Area of a planar convex polygon (explicit fan cross product)."""
    if P is None or len(P) < 3:
        return 0.0
    a = P[1:-1] - P[0]
    b = P[2:] - P[0]
    cx = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    cy = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    cz = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    s = np.array([cx.sum(), cy.sum(), cz.sum()])
    return 0.5 * float(np.sqrt(s @ s))


def _clean(pts: list) -> np.ndarray | None:
    """Drop consecutive duplicates; None if degenerate."""
    if len(pts) < 3:
        return None
    P = np.array(pts)
    keep = [0]
    for i in range(1, len(P)):
        if np.linalg.norm(P[i] - P[keep[-1]]) > EPS_GEOM:
            keep.append(i)
    if len(keep) > 1 and np.linalg.norm(P[keep[-1]] - P[keep[0]]) <= EPS_GEOM:
        keep.pop()
    P = P[keep]
    if len(P) < 3 or poly_area(P) < 1e-10:
        return None
    return P


def split_polygon(P: np.ndarray, n: np.ndarray, q: float):
    """Split planar convex polygon by ``n.x = q`` -> (part with n.x<=q, part with n.x>=q)."""
    d = P @ n - q
    if d.max() <= EPS_GEOM:
        return P, None
    if d.min() >= -EPS_GEOM:
        return None, P
    neg, pos = [], []
    m = len(P)
    for i in range(m):
        j = (i + 1) % m
        di, dj = d[i], d[j]
        if di <= EPS_GEOM:
            neg.append(P[i])
        if di >= -EPS_GEOM:
            pos.append(P[i])
        if (di < -EPS_GEOM and dj > EPS_GEOM) or (di > EPS_GEOM and dj < -EPS_GEOM):
            x = P[i] + (di / (di - dj)) * (P[j] - P[i])
            neg.append(x)
            pos.append(x)
    return _clean(neg), _clean(pos)


def split_regions(P: np.ndarray, n: np.ndarray, qs) -> list[tuple[int, np.ndarray]]:
    """Slice a polygon by parallel planes ``n.x = q_0 < q_1 < ...``: [(region, polygon)]."""
    out, rest = [], P
    for r, q in enumerate(qs):
        neg, pos = split_polygon(rest, n, q)
        if neg is not None:
            out.append((r, neg))
        rest = pos
        if rest is None:
            return out
    out.append((len(qs), rest))
    return out


@dataclass
class Face:
    """Planar face of a piece: outward unit normal, offset (n.x = b) and polygon."""

    n: np.ndarray
    b: float
    poly: np.ndarray


class Piece:
    """Convex polytope (B-rep) with its own FCC lattice: atom = c + R @ (lattice point).

    Lineage fields (``parent``, ``role``, ``n_split``, ``kc``) record how the piece was
    created; ``gen`` is the twin generation (0 = untouched parent orientation, +1 per
    mirror operation relative to its parent lattice)."""

    family_id: int | None
    lam_layers: int | None

    def __init__(self, pid: int, trd: int, R: np.ndarray, c: np.ndarray, gen: int,
                 faces: list[Face]):
        self.pid, self.trd, self.R, self.c, self.gen, self.faces = pid, trd, R, c, gen, faces
        self.parent: int = -1
        self.role: str = "root"
        self.n_split: np.ndarray | None = None
        self.kc: int = -1               # creating {111} variant (crystal frame); -1 = root
        # BSP lineage: half-spaces (normal, offset, strict) restricting the TRD's home
        # cell to this piece: ``normal.x <= offset`` (``< offset`` if strict).  The cut
        # plane belongs to the piece on its NEAR (low n.x) side (ties never occur for
        # lattice atoms: the cut sits at half-integer layer index).
        self.hs: list[tuple[np.ndarray, float, bool]] = []
        self.depth: int = 0
        self.verts = np.vstack([f.poly for f in faces])
        p0 = self.verts.mean(axis=0)
        self.area_faces = float(sum(poly_area(f.poly) for f in faces))
        self.vol = float(sum((f.b - f.n @ p0) * poly_area(f.poly) for f in faces) / 3.0)

    def extent(self, n: np.ndarray) -> tuple[float, float]:
        t = self.verts @ n
        return float(t.min()), float(t.max())


def _order_cut(pts: np.ndarray, n: np.ndarray) -> np.ndarray | None:
    """Cut polygon from the on-plane points (2-D convex hull in the plane)."""
    if len(pts) < 3:
        return None
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    xy = np.c_[pts @ e1, pts @ e2]
    try:
        h = ConvexHull(xy)
    except Exception:
        return None
    return _clean(list(pts[h.vertices]))


def clip_piece(faces: list[Face], n: np.ndarray, q: float):
    """Cut a polytope (list of faces) by ``n.x = q`` ->
    ``(neg_faces, pos_faces, cut_polygon)`` or None if the plane does not cut it.

    A plane that lies in a face of the polytope cuts nothing: one side would keep only that face and the new
    cut face, a body without volume.  Every face winds counter-clockwise about its outward normal; the cut
    polygon winds about ``n`` (the normal that points out of the near part)."""
    nf: list[Face] = []
    pf: list[Face] = []
    pts: list[np.ndarray] = []
    for f in faces:
        neg, pos = split_polygon(f.poly, n, q)
        for part, lst in ((neg, nf), (pos, pf)):
            if part is not None:
                lst.append(Face(f.n, f.b, part))
                pts.append(part[np.abs(part @ n - q) <= EPS_GEOM])
    if len(nf) < 3 or len(pf) < 3:
        return None
    cut = _order_cut(np.vstack(pts), n)
    if cut is None:
        return None
    nf.append(Face(n.copy(), q, cut))
    pf.append(Face(-n, -q, np.ascontiguousarray(cut[::-1])))
    return nf, pf, cut
