"""Tessellation whose grains are twin pieces (exact polytope path).

A twin piece is (TRD home cell) AND (half-spaces of its binary-space-partition planes), so
the ownership predicate is built from the PARENT tessellation's own ``owns`` -- which makes
the construction independent of the backend that produced the TRDs -- plus plane tests.
The pieces tile each TRD exactly (cut planes belong to the near side), hence the home
cells of all pieces tile the box exactly once, which is the property the atom fill relies
on (``Tessellation.owns``).

For polytope parents the class is a :class:`FlatTessellation` (``cells`` with exact faces,
neighbour ids and areas) so that the whole analysis/IO stack works unchanged.  Two
conventions differ from a Voronoi tessellation and are intentional:

* ``seeds[i]`` is the LATTICE ORIGIN ``c`` of piece i (atom = c + R @ lattice): the atom
  fill uses ``seeds`` as the lattice origin, and twin pieces have origins displaced by
  ``2 (m+u) d111 n`` from the TRD seed.  It is not necessarily inside the piece.
* ``margin`` first reduces a point to the periodic image nearest the piece's VERTEX CENTROID (not the
  lattice origin) and, where that image does not contain it, searches the 26 neighbouring images (a
  slanted piece reaches farther than L/2 from its centroid); ``grain_of`` searches the 27 images of the
  wrapped point in the TRD home frame.
"""
from __future__ import annotations

from itertools import product as iproduct

import numpy as np

from grainsmith.tessellation.flat import (
    WALL_NEIGHBOR_ID,
    FlatCell,
    FlatFace,
    FlatTessellation,
    _exact_margin_shell_mask,
)

_SHIFTS = np.array(list(iproduct((0, -1, 1), repeat=3)), dtype=np.float64)   # (0,0,0) first


def _halfspace_mask(X: np.ndarray, hs) -> np.ndarray:
    m = np.ones(len(X), dtype=bool)
    for nv, off, strict in hs:
        t = X @ nv
        m &= (t < off) if strict else (t <= off)
    return m


class TwinFlatTessellation(FlatTessellation):
    """Twin pieces of a polytope parent tessellation (see module docstring)."""

    def __init__(self, parent: FlatTessellation, result, engine) -> None:   # noqa: D107
        self._parent = parent
        self._L = np.asarray(parent._L, dtype=np.float64).copy()
        self._periodic = list(parent._periodic)
        M = result.n_pieces
        self._n = M
        self._seeds = np.asarray(result.origin, dtype=np.float64).copy()
        self._trd = np.asarray(result.trd_of, dtype=np.int64).copy()
        new_to_old = {v: k for k, v in result.old_to_new.items()}
        pcs = [engine.pieces[new_to_old[i]] for i in range(M)]
        self._hs = [p.hs for p in pcs]
        self._pieces_of_trd: dict[int, list[int]] = {}
        for i, t in enumerate(self._trd):
            self._pieces_of_trd.setdefault(int(t), []).append(i)
        self._centroid = np.array([p.verts.mean(axis=0) for p in pcs])
        faces: list[list[FlatFace]] = [[] for _ in range(M)]
        adj: set[tuple[int, int]] = set()
        o2n = result.old_to_new
        for cid in sorted(engine.contacts):
            c = engine.contacts[cid]
            a, b = o2n[c.a], o2n[c.b]
            dist_ab = float(np.linalg.norm(self._centroid[b] + c.s - self._centroid[a]))
            faces[a].append(FlatFace(neighbor_id=b, vertices=c.poly.copy(), area=c.area,
                                     unit_normal=c.n.copy(), seed_distance=dist_ab))
            faces[b].append(FlatFace(neighbor_id=a, vertices=c.poly - c.s[None, :],
                                     area=c.area, unit_normal=-c.n,
                                     seed_distance=dist_ab))
            if a != b:
                adj.add((min(a, b), max(a, b)))
        self._adj = sorted(adj)
        self._cells = []
        for i, p in enumerate(pcs):
            v = np.unique(np.round(p.verts, 9), axis=0) - self._seeds[i]
            self._cells.append(FlatCell(grain_id=i, vertices=v, faces=faces[i],
                                        volume=float(p.vol)))
        self.twin_result = result
        self.triple_line_length_A: float | None = None
        """Total length (A) of the triple lines of the CRYSTAL DOMAINS, set by the commensurate builder
        (``diagnostics.triple_lines``).  ``None`` where the piece-level cell faces are exact (random TRDs):
        a statistic that counts the edges of ``cells`` finds ghost lines wherever a periodic box face cuts
        one crystal into pieces (the faces between them are no boundary) and double counts lines whose
        views are cut differently by the pieces, so it should use this value when it is not ``None``."""

    # -- Tessellation interface ------------------------------------------
    def owns(self, X: np.ndarray, i: int) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        if len(X) == 0:
            return np.zeros(0, dtype=bool)
        m = _halfspace_mask(X, self._hs[i])
        idx = np.nonzero(m)[0]
        if len(idx):
            m[idx] = self._parent.owns(X[idx], int(self._trd[i]))
        return m

    def grain_of(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        W = X.copy()
        for ax in range(3):
            if self._periodic[ax]:
                W[:, ax] %= self._L[ax]
                col = W[:, ax]
                col[col >= self._L[ax]] = 0.0
        trd = self._parent.grain_of(W)
        out = np.empty(len(W), dtype=np.int32)
        for t in np.unique(trd):
            sel = np.nonzero(trd == t)[0]
            pieces = self._pieces_of_trd[int(t)]
            out[sel] = pieces[0]
            if len(pieces) == 1:
                continue
            todo = sel
            for s in _SHIFTS:
                if not len(todo):
                    break
                Y = W[todo] + s * self._L
                inside = self._parent.owns(Y, int(t))
                hit = todo[inside]
                Yh = Y[inside]
                for p in pieces:
                    mm = _halfspace_mask(Yh, self._hs[p])
                    out[hit[mm]] = p
                    hit, Yh = hit[~mm], Yh[~mm]
                todo = todo[~inside]
        return out

    def margin(self, X: np.ndarray, i: int) -> np.ndarray:
        """Signed plane distance to the boundary of piece ``i``: ``min_f (b_f - n_f . x)`` over the
        faces of the polytope, positive inside, ``<= 0`` outside.

        The piece lives in its TRD's home frame, so the point must be taken to the periodic image
        in which that polytope is.  The first guess is the image nearest the piece's vertex
        centroid; that is right whenever the piece reaches less than L/2 from its centroid along
        every periodic axis.  A piece cut from a slanted {111} family reaches farther (up to ~L), so a
        point inside it can be thrown to the wrong image and get a margin of order -L.  Every point
        whose first-guess margin is not positive is therefore re-evaluated in the 26 neighbouring
        images and takes the best (largest) margin: inside the polytope in exactly one image the
        margin is the positive plane distance there; inside no image it is the least negative
        one, i.e. the distance to the nearest image of the piece, continuous across the boundary.
        Points the first guess already puts inside are returned bit for bit as before."""
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        center = self._centroid[i]
        dx = X - center
        wraps = np.zeros_like(dx)
        for ax in range(3):
            if self._periodic[ax]:
                wraps[:, ax] = np.round(dx[:, ax] / self._L[ax])
                dx[:, ax] -= wraps[:, ax] * self._L[ax]
        margins = self._plane_margin(center + dx, i)
        todo = np.nonzero(margins <= 0.0)[0]
        if len(todo):
            best = margins[todo]
            Xt, wt = X[todo], wraps[todo]
            for s in _SHIFTS[1:]:
                if any(s[ax] != 0.0 and not self._periodic[ax] for ax in range(3)):
                    continue
                # the image of the point at (nearest-centroid image) + s L, built from X itself
                best = np.maximum(best, self._plane_margin(Xt - (wt - s) * self._L, i))
            margins[todo] = best
        return margins

    def _plane_margin(self, Xl: np.ndarray, i: int) -> np.ndarray:
        """``min_f (b_f - n_f . x)`` over the non-wall faces of piece ``i`` in the frame of ``Xl``."""
        margins = np.full(len(Xl), np.inf, dtype=np.float64)
        for face in self._cells[i].faces:
            if face.neighbor_id == WALL_NEIGHBOR_ID:
                continue
            margins = np.minimum(margins, (face.vertices[0] - Xl) @ face.unit_normal)
        return margins

    def gb_shell_lower_bound(self, pos, grain, cutoff, workers=1):
        """Exact per-piece face-plane shell (pieces are convex polytopes; see
        ``flat._exact_margin_shell_mask`` for the support-hyperplane argument)."""
        return _exact_margin_shell_mask(self, pos, grain, cutoff)

    @property
    def parent(self) -> FlatTessellation:
        """The TRD-level tessellation the pieces were cut from."""
        return self._parent

    @property
    def trd_of(self) -> np.ndarray:
        return self._trd.copy()
