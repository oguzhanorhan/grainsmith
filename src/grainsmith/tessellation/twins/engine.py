"""Exact (convex-polytope) coherent-twin engine.

Construction (intent, not mechanics)
------------------------------------
* A *twin-related domain* (TRD) is one grain of any tessellation backend: it is the
  region grown from one nucleus, with one parent lattice (orientation ``R``, origin
  ``c`` = its seed).  Voronoi <-> nucleation + growth; the TRD boundary is a random
  high-angle boundary.
* Inside a TRD, annealing twins are created by a multi-generation binary space
  partition by {111} planes of the lattice of the piece being cut.  A piece with lattice
  (R, c) is cut by planes ``n.(x - c) = (m + 1/2) d111`` (``n = +-R v_k``, ``v_k`` one of
  the four <111>); the cut sits at HALF-integer layer index so it never contains an
  atom.  The far side receives the mirror image of the lattice through the mirror layer
  ``n.(x-c) = (m + u) d111`` (parity ``u`` in {0,1}: the atomic layer just below/above the
  plane): ``R_twin = R Rot180(v_k)``, ``c_twin = c + 2 (m+u) d111 n``.  Both parities give
  a perfect coherent twin, but their lattice origins differ by ``2 d111 n``, which matters
  for the registry of contacts with the OTHER planes -- hence the parity is drawn and
  the gates below decide.
* ``lamella`` mode cuts with two planes (X | T | X'), X' = the parent orientation again
  with origin ``c + 2 (m2 - m1) d111 n``; ``bsp`` mode with one plane.

Gates applied to every candidate split (all mandatory unless stated)
--------------------------------------------------------------------
1. **identity** -- a contact between two pieces of the SAME orientation is accepted
   only if ``perfect`` (the translation between the lattices is a lattice vector: one
   continuous crystal) or, with ``identity_gate: lattice_inherit``, ``inherited`` (same
   orientation as the parent TRD, same TRD, descends from a TRD/own-image face and
   ``c_b - c_a`` is a lattice vector: its misfit equals the pre-existing self-join misfit
   eps0, no new defect type).  ``identity_gate: reject`` rejects every identity contact.
2. **registry** -- every new strict-Sigma3 contact whose plane is {111} in both lattices
   must be a PERFECT coherent twin in 3-D: plane at a half-integer layer of both lattices
   (1-D) AND lattice b = mirror image of lattice a through the mirror layer up to a FCC
   vector (in-plane and normal offsets).  The 1-D test alone is insufficient (an in-plane
   offset puts atoms on top of each other across the plane).
3. **thickness** -- cut-plane layers m_min (each new piece's extent along the cut normal
   >= m_min d111) AND mirror-layer separation s >= s_min of any piece bounded by two
   parallel coherent planes (s = 1 is an intrinsic and s = 2 an extrinsic stacking fault of
   the surrounding crystal, not a twin lamella).
4. **volume** -- new pieces have volume >= ``min_piece_volume``.
5. **wedge/chord rule R1** (optional, default off; see :mod:`.wedge`).

Bookkeeping is exact: every piece is a convex polytope, every grain boundary a list of
*contacts* ``(a, b, shift, planar polygon)`` with ``x_a = y_b + shift``; a split clips the
polygons of the contacts of the split piece and adds the cut polygon, so the sum of the
contact areas touching a piece equals its surface area.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np

from grainsmith.errors import TessellationError
from grainsmith.tessellation.twins import crystallography as xtal
from grainsmith.tessellation.twins.params import TwinParams
from grainsmith.tessellation.twins.polytope import (
    Face,
    Piece,
    clip_piece,
    poly_area,
    split_regions,
)

REASONS = ("thickness", "volume", "degenerate", "not_closer", "no_piece", "identity",
           "registry", "stack", "sliver")

OVERLAP_MIN_A2: float = 1.0e-6
"""A^2; two coherent faces of a crystal domain bound one lamella only if their projections along the plane
normal share more than this area (edge contact and round-off are no overlap)."""

_MIN_SHIFT_RANGE: int = 2
"""Box translations (in box vectors, on every axis) that the partner search of a crystal domain always tries,
whatever the extent of its faces demands (:meth:`TwinEngine._domain_pair_separations`)."""


def _plane_basis(n: np.ndarray) -> np.ndarray:
    """(2, 3) orthonormal basis of the plane normal to the unit vector ``n``."""
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return np.array([e1, np.cross(n, e1)])


def _convex_overlap_area(P: np.ndarray, Q: np.ndarray) -> float:
    """Area of the intersection of two convex polygons, vertex arrays ``(m, 2)`` of either orientation
    (Sutherland-Hodgman clipping of ``P`` by the edges of ``Q``)."""
    def signed(A):
        return 0.5 * float(np.sum(A[:, 0] * np.roll(A[:, 1], -1) - np.roll(A[:, 0], -1) * A[:, 1]))
    if len(P) < 3 or len(Q) < 3:
        return 0.0
    if signed(Q) < 0.0:
        Q = Q[::-1]
    out = P
    for i in range(len(Q)):
        if len(out) == 0:
            return 0.0
        a, e = Q[i], Q[(i + 1) % len(Q)] - Q[i]
        side = e[0] * (out[:, 1] - a[1]) - e[1] * (out[:, 0] - a[0])       # >= 0: inside (Q counter-clockwise)
        keep = []
        for k in range(len(out)):
            p, q = out[k], out[(k + 1) % len(out)]
            sp, sq = side[k], side[(k + 1) % len(out)]
            if sp >= 0.0:
                keep.append(p)
            if (sp >= 0.0) != (sq >= 0.0):
                keep.append(p + (sp / (sp - sq)) * (q - p))
        out = np.array(keep).reshape(-1, 2)
    return abs(signed(out)) if len(out) >= 3 else 0.0


@dataclass
class FaceN(Face):
    """Envelope face with the id of the neighbouring TRD (-1 = free surface)."""

    nbr: int = -1


@dataclass
class Envelope:
    idx: int
    faces: list[FaceN]
    seed: np.ndarray
    volume: float


class _PieceLattice(Protocol):
    """Minimal lattice interface shared by polytope ``Piece`` and sample-based ``SPiece``."""

    R: np.ndarray
    c: np.ndarray
    trd: int


@dataclass
class Contact:
    """One planar grain-boundary patch between pieces ``a`` and ``b``: ``x_a = y_b + s``."""

    a: int
    b: int
    s: np.ndarray                  # frame shift
    poly: np.ndarray               # polygon in a's frame
    n: np.ndarray                  # unit normal pointing from a to b
    kind: str                      # 'env' (descends from a TRD-TRD face) | 'split'
    area: float = 0.0
    cid: int = -1
    s3: bool = False               # strict Sigma3 (disorientation <= 1e-6 deg from exact)
    s9: bool = False               # strict Sigma9
    coh: bool = False              # coherent twin: strict Sigma3 + {111} both + 3-D registry
    reg_fail: bool = False         # strict Sigma3 on {111} but NOT in registry (gate failure)
    delta: int = 0                 # mirror-layer side (+1/-1 along n), 0 if not coherent
    perfect: bool | None = None    # same orientation and lattice-continuous (identity_class 'perfect'); None = not evaluated yet


class CrystalDomains(NamedTuple):
    """The crystal domains of a finished microstructure, indexed by FINAL piece id (see
    :meth:`TwinEngine.domain_table`)."""

    label: np.ndarray            # (M,) int64: lowest final piece id of the domain of the piece
    percolating: np.ndarray      # (M,) bool: the domain of the piece touches its own periodic image


@dataclass
class Plan:
    parent: int
    pieces: list[Piece]
    removed: list[int]
    added: list[Contact]
    dA_tot: float
    dA_coh: float
    dA_s9: float
    info: dict


# --------------------------------------------------------------------------
def mirror_side(fcc: xtal.Fcc, Ra, ca, Rb, cb_in_a, n, q, tol: float = 1e-6) -> int:
    """Full 3-D registry of a coherent contact (plane ``n.x = q``; lattices (Ra, ca),
    (Rb, cb) in a's frame).  Returns the mirror-layer side ``delta`` (+1: mirror layer at
    ``q + d111/2``, -1: at ``q - d111/2``, along ``n``) if lattice b is the mirror image
    of lattice a through that layer up to a FCC lattice vector and a cubic symmetry of
    b's frame; 0 otherwise.
    """
    v = Ra.T @ n
    RT = Ra @ xtal.rot180(v)
    for sgn in (-1, 1):
        ca_r = ca - 2.0 * (n @ ca - (q + 0.5 * sgn * fcc.d111)) * n
        for op in xtal.CUBIC_O:
            if np.abs(RT @ op - Rb).max() < 1e-8:
                if xtal.is_fcc_vector(Rb.T @ (cb_in_a - ca_r) / fcc.a, tol):
                    return sgn
    return 0


def m_range(fcc: xtal.Fcc, X: Piece, n: np.ndarray, m_min: int) -> tuple[int, int]:
    """Admissible integer layer indices ``m`` (plane at (m+1/2) d111 in X's lattice) such
    that both sides keep a thickness >= m_min d111 along n.  Empty if lo > hi."""
    lo, hi = X.extent(n)
    u0 = (lo - n @ X.c) / fcc.d111
    u1 = (hi - n @ X.c) / fcc.d111
    return (int(np.ceil(u0 + m_min - 0.5 - 1e-9)),
            int(np.floor(u1 - m_min - 0.5 + 1e-9)))


def mirror_separation(ms_layers, ups) -> int:
    """Mirror-layer separation s = (m2 + u2) - (m1 + u1) of a lamella."""
    return int((ms_layers[1] + ups[1]) - (ms_layers[0] + ups[0]))


# --------------------------------------------------------------------------
def _echelon_basis(vectors: list[tuple[int, ...]]) -> list[tuple[int, list[int]]]:
    """Echelon basis ``[(pivot column, row), ...]`` (pivot > 0, columns ascending, zeros left of the pivot) of the
    lattice of Z^3 spanned by *vectors*: integer Gaussian elimination by Euclid's algorithm."""
    rows = [list(v) for v in vectors if any(v)]
    basis: list[tuple[int, list[int]]] = []
    for col in range(3):
        while True:
            live = [r for r in rows if r[col] != 0]
            if len(live) <= 1:
                break
            piv = min(live, key=lambda r: abs(r[col]))
            for r in live:
                if r is not piv:
                    q = r[col] // piv[col]
                    for j in range(3):
                        r[j] -= q * piv[j]
        live = [r for r in rows if r[col] != 0]
        if live:
            piv = live[0]
            if piv[col] < 0:
                piv[:] = [-x for x in piv]
            basis.append((col, piv))
            rows = [r for r in rows if r is not piv]
        rows = [r for r in rows if any(r)]
    return basis


def _reduce_image(rel: tuple[int, ...], basis: list[tuple[int, list[int]]]) -> tuple[int, ...]:
    """Canonical representative of the class of *rel* modulo the lattice of *basis* (:func:`_echelon_basis`)."""
    v = list(rel)
    for col, row in basis:
        q = v[col] // row[col]
        if q:
            v = [x - q * y for x, y in zip(v, row, strict=True)]
    return tuple(v)


class TwinEngine:
    """Exact polytope microstructure with twin gates (see module docstring)."""

    def __init__(self, envs: list[Envelope], R_parent: np.ndarray, L: np.ndarray,
                 params: TwinParams):
        self.P = params
        self.fcc = xtal.Fcc(params.a)
        self.L = np.asarray(L, dtype=np.float64)
        self.envs = envs
        self.R_parent = np.asarray(R_parent, dtype=np.float64)
        self.pieces: dict[int, Piece] = {}
        self.contacts: dict[int, Contact] = {}
        self.pc: dict[int, set[int]] = {}
        self.next_pid = 0
        self.next_cid = 0
        self.A_tot = 0.0
        self.A_coh = 0.0
        self.A_s9 = 0.0
        self.A_split_created = 0.0
        self.splits: list[dict] = []
        for e in envs:
            p = Piece(self.next_pid, e.idx, self.R_parent[e.idx], e.seed.copy(), 0,
                      [Face(f.n, f.b, f.poly) for f in e.faces])
            self.pieces[p.pid] = p
            self.pc[p.pid] = set()
            self.next_pid += 1
        self._init_env_contacts()

    # -- TRD-TRD faces (periodic partner matching) ------------------------
    def _init_env_contacts(self) -> None:
        L = self.L
        flist = []
        for e in self.envs:
            for k, f in enumerate(e.faces):
                if f.nbr < 0:
                    raise TessellationError(
                        "twins: free-surface (wall) faces are not supported; the twin "
                        "construction needs a fully periodic box (resolve Rule 31).")
                cr = np.cross(f.poly[1:-1] - f.poly[0], f.poly[2:] - f.poly[0])
                w = 0.5 * np.linalg.norm(cr, axis=1)
                cen = (((f.poly[0] + f.poly[1:-1] + f.poly[2:]) / 3) * w[:, None]).sum(0) / w.sum()
                flist.append((e.idx, k, f.nbr, cen, float(w.sum()), f.n, f))
        by: dict = {}
        for t in flist:
            by.setdefault((t[0], t[2]), []).append(t)
        seen = set()
        for (i, k, j, cen, A, n, f) in flist:
            best = None
            for (i2, k2, _j2, cen2, A2, n2, _f2) in by.get((j, i), []):
                if (i2, k2) == (i, k):
                    continue
                sh = cen - cen2
                res = sh - L * np.round(sh / L)
                if (np.abs(res).max() < 1e-6 and abs(A - A2) < 1e-6 * A
                        and n @ n2 < -1 + 1e-9):
                    err = np.abs(res).max()
                    if best is None or err < best[0]:
                        best = (err, i2, k2, np.round(sh / L) * L)
            if best is None:
                raise TessellationError(
                    f"twins: no periodic partner for the TRD face ({i},{k}) -> TRD {j}; "
                    "the envelope tessellation is not a clean periodic polytope tiling.")
            key = frozenset([(i, k), (best[1], best[2])])
            if key in seen:
                continue
            seen.add(key)
            c = Contact(a=i, b=best[1], s=best[3], poly=f.poly.copy(), n=n.copy(),
                        kind="env")
            self._add_contact(c)
        self.A_env0 = self.A_tot
        self._flags(list(self.contacts.values()), None)
        self.A_coh = float(sum(c.area for c in self.contacts.values() if c.coh))
        self.A_s9 = float(sum(c.area for c in self.contacts.values() if c.s9))

    def _add_contact(self, c: Contact) -> None:
        c.area = poly_area(c.poly)
        c.cid = self.next_cid
        self.next_cid += 1
        self.contacts[c.cid] = c
        self.pc[c.a].add(c.cid)
        self.pc[c.b].add(c.cid)
        self.A_tot += c.area

    # -- flags ------------------------------------------------------------
    @property
    def f3(self) -> float:
        return self.A_coh / self.A_tot

    @property
    def f9(self) -> float:
        return self.A_s9 / self.A_tot

    def _look(self, extra: dict | None, pid: int) -> Piece:
        return extra[pid] if extra and pid in extra else self.pieces[pid]

    def _flags(self, cs: list[Contact], extra: dict | None) -> None:
        """Set s3, s9, coh, reg_fail, delta of contacts (orientation pairs evaluated once)."""
        if not cs:
            return
        keys: dict = {}
        idx = []
        for c in cs:
            idx.append(keys.setdefault((c.a, c.b), len(keys)))
        ks = list(keys)
        Ra = np.array([self._look(extra, a).R for a, _ in ks])
        Rb = np.array([self._look(extra, b).R for _, b in ks])
        s3, s9, _ = xtal.pair_flags(Ra, Rb)
        for c, i in zip(cs, idx, strict=True):
            c.s3, c.s9 = bool(s3[i]), bool(s9[i])
            c.coh, c.reg_fail, c.delta = False, False, 0
            if not c.s3:
                continue
            pa, pb = self._look(extra, c.a), self._look(extra, c.b)
            if (xtal.plane_dev_from_111_deg(pa.R, c.n) > xtal.COHERENT_TOL_DEG
                    or xtal.plane_dev_from_111_deg(pb.R, c.n) > xtal.COHERENT_TOL_DEG):
                continue                                    # incoherent Sigma3
            q = float(np.mean(c.poly @ c.n))
            d = self.fcc.d111
            ok1d = True
            for piece, qq in ((pa, q), (pb, q - float(c.n @ c.s))):
                e = (qq - float(c.n @ piece.c)) / d - 0.5
                if abs(e - np.round(e)) * d > 1e-6:
                    ok1d = False
            delta = (mirror_side(self.fcc, pa.R, pa.c, pb.R, pb.c + c.s, c.n, q)
                     if ok1d else 0)
            if delta:
                c.coh, c.delta = True, delta
            else:
                c.reg_fail = True

    # -- identity classification -----------------------------------------
    def identity_class(self, pa: _PieceLattice, pb: _PieceLattice, c: Contact) -> str:
        """'perfect' | 'inherited' | 'new_misfit' for a same-orientation contact."""
        a = self.P.a
        if xtal.offset_in_lattice(pa.R, pb.c + c.s - pa.c, a):
            return "perfect"
        if (c.kind == "env" and pa.trd == pb.trd
                and xtal.pair_flags(self.R_parent[pa.trd][None], pa.R[None])[2][0]
                and xtal.offset_in_lattice(pa.R, pb.c - pa.c, a)):
            return "inherited"
        return "new_misfit"

    # -- gates ------------------------------------------------------------
    def _gate(self, added: list[Contact], extra: dict, removed: list[int]) -> str:
        keys: dict = {}
        for c in added:
            keys.setdefault((c.a, c.b), len(keys))
        ks = list(keys)
        Ra = np.array([self._look(extra, a).R for a, _ in ks])
        Rb = np.array([self._look(extra, b).R for _, b in ks])
        _, _, ident = xtal.pair_flags(Ra, Rb)
        for c in added:
            c.perfect = False
        if ident.any():
            if self.P.identity_gate == "reject":
                return "identity"
            for c in added:
                if not ident[keys[(c.a, c.b)]]:
                    continue
                cl = self.identity_class(self._look(extra, c.a), self._look(extra, c.b), c)
                if cl not in ("perfect", "inherited"):
                    return "identity"
                c.perfect = cl == "perfect"
        if any(c.reg_fail for c in added):
            return "registry"
        if not self._stack_ok(added, extra, removed):
            return "stack"
        return ""

    def _plane_faces(self, pid: int, extra: dict | None, removed: set,
                     added: list[Contact]):
        """Coherent faces of piece ``pid``: (n_out, t, delta_out, polygon) with the plane at
        ``n_out . x = t``, the mirror layer at ``t + delta_out d111/2`` along n_out and the face polygon in
        the frame of the piece."""
        faces = []
        cons = [self.contacts[cid] for cid in self.pc.get(pid, ()) if cid not in removed]
        cons += [c for c in added if pid in (c.a, c.b)]
        for c in cons:
            if not c.coh:
                continue
            q = float(np.mean(c.poly @ c.n))
            if c.a == pid:
                faces.append((c.n, q, c.delta, c.poly))
            if c.b == pid:
                faces.append((-c.n, -(q - float(c.n @ c.s)), -c.delta, c.poly - c.s))
        return faces

    def _plane_records(self, pid: int, extra: dict | None, removed: set,
                       added: list[Contact]):
        """Coherent planes bounding piece ``pid``: (n_out, t, delta_out) with the plane at
        ``n_out . x = t`` and the mirror layer at ``t + delta_out d111/2`` along n_out."""
        return [(n, t, dl) for n, t, dl, _poly in self._plane_faces(pid, extra, removed, added)]

    def piece_separations(self, recs) -> list[int]:
        """Mirror-layer separations s of every antiparallel pair of coherent planes."""
        d = self.fcc.d111
        out = []
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                n1, t1, d1 = recs[i]
                n2, t2, d2 = recs[j]
                if n1 @ n2 < -1 + 1e-9:
                    s = (t1 + t2) / d + 0.5 * (d1 + d2)
                    out.append(int(round(s)))
        return out

    # -- crystal domains (pieces joined by perfect continuations) ---------
    def perfect_contacts(self) -> set[int]:
        """Ids of the contacts between pieces of the SAME orientation whose lattices continue each other
        exactly (``identity_class == 'perfect'``): the two pieces are one crystal, the contact is no
        boundary (a periodic box face or a cut that a twin family leaves in a matrix band)."""
        keys: dict = {}
        for c in self.contacts.values():
            keys.setdefault((c.a, c.b), len(keys))
        if not keys:
            return set()
        ks = list(keys)
        Ra = np.array([self.pieces[a].R for a, _ in ks])
        Rb = np.array([self.pieces[b].R for _, b in ks])
        ident = xtal.pair_flags(Ra, Rb)[2]
        return {cid for cid, c in self.contacts.items()
                if ident[keys[(c.a, c.b)]]
                and self.identity_class(self.pieces[c.a], self.pieces[c.b], c) == "perfect"}

    def crystal_domains(self) -> tuple[dict[int, int], dict[int, np.ndarray]]:
        """Connected components of the pieces under perfect contacts: ``label[pid]`` (the lowest piece id
        of the domain) and ``off[pid]`` (integer box-vector multiples): a point ``y`` of piece ``pid`` sits
        at ``y + off[pid] * L`` in the unwrapped frame of its domain.  The frame is a spanning-tree
        placement: every piece is placed once, adjacent pieces abut, so the placed pieces are a connected
        part of the domain in the covering space (a periodic band is one slab, not a chain of bands).
        Without perfect contacts every piece is its own domain with ``off = 0``."""
        adj: dict[int, list] = {pid: [] for pid in self.pieces}
        for cid in sorted(self.perfect_contacts()):
            c = self.contacts[cid]
            k = np.rint(c.s / self.L).astype(np.int64)         # x_a = y_b + s: b's frame is a's + s
            adj[c.a].append((c.b, k))
            adj[c.b].append((c.a, -k))
        label: dict[int, int] = {}
        off: dict[int, np.ndarray] = {}
        for root in sorted(self.pieces):
            if root in label:
                continue
            label[root], off[root] = root, np.zeros(3, dtype=np.int64)
            queue = [root]
            for u in queue:
                for v, k in adj[u]:
                    if v not in label:
                        label[v], off[v] = root, off[u] + k
                        queue.append(v)
        return label, off

    def domain_table(self, old_to_new: dict[int, int]) -> CrystalDomains:
        """The crystal domains by FINAL piece id (``old_to_new`` maps the engine's ids to the final ones):
        ``label[i]`` is the lowest final id of the domain of piece ``i`` (a piece without perfect contact is
        its own domain), ``percolating[i]`` says that this domain touches its own periodic image.

        Exact test, in the spanning-tree frame of :meth:`crystal_domains`.  A contact between two members a and
        b of one domain (any identity class, a == b included, positive area) with box shift ``k``
        (``x_a = y_b + k L``) joins the two pieces in the covering space at the offset ``off[a] + k - off[b]``
        from where the tree placed them; this winding is zero for every contact that the tree itself used and
        for every contact that closes a cycle without going round the torus.  It is non-zero iff the domain
        meets its own image: the placed pieces are one connected body in the covering space, and a second
        copy of it touches the first through that contact.  The domain percolates iff some winding is non-zero.
        Every face of a piece is a contact, so no other way for a domain to meet itself exists."""
        label, off = self.crystal_domains()
        low: dict[int, int] = {}
        for old, new in old_to_new.items():
            low[label[old]] = min(low.get(label[old], new), new)
        wraps: set[int] = set()
        for c in self.contacts.values():
            if label[c.a] != label[c.b] or not c.area > 0.0:
                continue
            k = np.rint(c.s / self.L).astype(np.int64)
            if (off[c.a] + k - off[c.b]).any():
                wraps.add(label[c.a])
        m = len(old_to_new)
        lab = np.empty(m, dtype=np.int64)
        perc = np.empty(m, dtype=bool)
        for old, new in old_to_new.items():
            lab[new] = low[label[old]]
            perc[new] = label[old] in wraps
        return CrystalDomains(lab, perc)

    def domain_face_counts(self, old_to_new: dict[int, int]) -> np.ndarray:
        """``(M,)`` int: the number of faces F of the crystal domain of every FINAL piece (each member carries the
        value of its domain; ``old_to_new`` maps the engine's ids to the final ones).

        F is the number of distinct pairs (neighbour domain E, relative lattice image) that the domain has a
        contact of positive area with.  A contact between member a of D and piece b of E with box shift ``k``
        (``x_a = y_b + k L``) puts a point of the contact at ``x + off[a] L`` in the spanning-tree frame of D and at
        ``x - k L + off[b] L`` in that of E (:meth:`crystal_domains`): the two frames differ by the translation
        ``off[a] + k - off[b]`` (box vectors), the relative image of the contact; seen from E it is the negative.
        Contacts of D with E in one relative image are one face: a face of D that a boundary between two members
        crosses is a contact of each member it touches (coplanar faces of one physical face).  Not counted: the
        contacts between two members of D and the contacts of D with its own image (both have E == D: the first
        are interior, the second are the self-image faces of a percolating domain), and the free surfaces, which
        are no contacts.  For a domain of one piece the count is the number of positive-area grain-grain faces of
        the piece, because two convex polytopes share at most one face per relative translation.

        A domain of SEVERAL pieces that touches its own image (percolating) is an infinite body in the covering
        space, invariant under the box vectors w (``off[a] + k - off[b]`` of its self contacts) that generate a
        lattice ``Lambda_D``.  The spanning tree places each member in one of the images that this lattice maps
        onto each other, and which one depends on the order in which the tree reached it, so the relative image
        is defined modulo ``Lambda_D + Lambda_E`` (a lattice of a domain of one piece, whose frame is its own, is
        left out).  Two contacts whose relative images differ by an element of that lattice are contacts of the
        same two bodies of the covering space, one face; reading the images exactly would count the pieces of one
        sheet again for every piece that the tree happened to place one image away.  Without a percolating
        domain of several pieces the lattice is trivial and the images are compared exactly."""
        label, off = self.crystal_domains()
        n_members: dict[int, int] = {}
        for lab in label.values():
            n_members[lab] = n_members.get(lab, 0) + 1
        windings: dict[int, list[tuple[int, ...]]] = {}
        faces: list[tuple[int, int, tuple[int, ...]]] = []
        for c in self.contacts.values():
            if not c.area > 0.0:
                continue
            da, db = label[c.a], label[c.b]
            rel = tuple(int(x) for x in off[c.a] + np.rint(c.s / self.L).astype(np.int64) - off[c.b])
            if da != db:
                faces.append((da, db, rel))
            elif any(rel) and n_members[da] > 1:
                windings.setdefault(da, []).append(rel)
        bases: dict[tuple[int, int], list[tuple[int, list[int]]]] = {}

        def image(da: int, db: int, rel: tuple[int, ...]) -> tuple[int, ...]:
            pair = (da, db) if da <= db else (db, da)
            if pair not in bases:
                bases[pair] = _echelon_basis(windings.get(da, []) + windings.get(db, []))
            return _reduce_image(rel, bases[pair])

        keys: dict[int, set[tuple[int, tuple[int, ...]]]] = {}
        for da, db, rel in faces:
            keys.setdefault(da, set()).add((db, image(da, db, rel)))
            keys.setdefault(db, set()).add((da, image(da, db, tuple(-x for x in rel))))
        counts = np.zeros(len(old_to_new), dtype=np.int64)
        for old, new in old_to_new.items():
            counts[new] = len(keys.get(label[old], ()))
        return counts

    def domain_extent(self, members: list[int], off: dict[int, np.ndarray], n: np.ndarray) -> float:
        """Extent (A) along ``n`` of the placed pieces of one crystal domain."""
        lo: float | None = None
        hi: float | None = None
        for pid in members:
            a, b = self.pieces[pid].extent(n)
            sh = float(n @ (off[pid] * self.L))
            lo = a + sh if lo is None else min(lo, a + sh)
            hi = b + sh if hi is None else max(hi, b + sh)
        assert lo is not None and hi is not None, "a crystal domain has at least one piece"
        return float(hi - lo)

    def _domain_pair_separations(self, faces, max_gap: float | None = None) -> list[int]:
        """Mirror-layer separations of the lamellae of ONE crystal domain from its coherent faces
        ``(n_out, t, delta_out, polygon)`` in the domain frame.

        A face and an antiparallel face bound a lamella only if the lamella is there: the two faces have to
        overlap, in projection along the plane normal, with positive area (the pieces of a stepped, non-convex
        domain have faces side by side that are no slab).  Every face is paired with the NEAREST antiparallel
        face that it overlaps, the partner being searched among the faces of the domain and ALL their box images
        (the pieces sit in a spanning-tree frame that places them up to several box vectors from each other, and
        the partner may overlap only through a box vector).  Faces of one plane that several pieces carry are one
        record; coplanar records differ in the mirror parity ``delta``, which moves the separation by one, so
        among the overlapping partners at the nearest gap the smallest separation is kept.  ``max_gap`` (layers)
        drops partners farther than that: a pair beyond it cannot be a violation of a separation limit, which is
        all the construction gate asks.

        Box translations searched.  Let ``i`` be a face with unit normal ``n`` on the plane ``n.x = t_i``, and
        ``j`` an antiparallel face on ``-n.x = T_j``, moved by ``w L`` (``w`` an integer vector).  The moved face
        overlaps ``i`` in projection along ``n`` only if some ``x`` of ``i`` and ``y`` of ``j`` satisfy
        ``x - y - w L = tau n``; projecting on ``n`` gives ``tau = t_i + T_j - n.(w L)``, the distance between the
        two planes, ``tau = gap * d111``.  Hence on every axis ``|w_k| L_k <= |x_k - y_k| + |tau| |n_k|
        <= W_k + gap d111 |n_k|`` with ``W_k`` the extent on that axis of ALL face vertices handed in.  A partner
        at ``gap <= G`` therefore needs ``|w_k| <= K_k = (W_k + G d111 |n_k|) / L_k``: the search covers exactly
        this box (at least ``+-_MIN_SHIFT_RANGE``), and it contains every overlapping partner at ``gap <= G``
        in any spanning-tree frame -- the frame only moves ``W``.  The nearest partner is exact whenever it lies
        within ``G = max_gap`` (the gate) or, in the audit (no ``max_gap``), within ``G = s_min + 1``: a
        separation below ``s_min`` needs ``gap < s_min + 1`` because ``s >= gap - 1``, so the gate and the final
        measurement see exactly the same violations; farther partners are listed (as before) when they lie in the
        box and are informational."""
        d = self.fcc.d111
        recs: list = []
        for n_out, t, dl, poly in faces:
            for r in recs:
                if np.abs(n_out - r[0]).max() < 1e-9 and abs(t - r[1]) < 1e-6 and dl == r[2]:
                    r[3].append(poly)
                    break
            else:
                recs.append([n_out, t, dl, [poly]])
        if len(recs) < 2:
            return []
        N = np.array([r[0] for r in recs])
        T = np.array([r[1] for r in recs])
        verts = np.vstack([p for r in recs for p in r[3]])
        extent = verts.max(axis=0) - verts.min(axis=0)                  # W_k
        window = float(self.P.s_min) + 1.0 if max_gap is None else float(max_gap)
        pairs: dict = {}
        for i, (n1, t1, d1, polys1) in enumerate(recs):
            partners = [j for j in range(len(recs)) if j != i and n1 @ N[j] < -1 + 1e-9]   # antiparallel planes only
            if not partners:
                continue
            reach = np.maximum(_MIN_SHIFT_RANGE, np.ceil((extent + window * d * np.abs(n1)) / self.L - 1e-9))
            w = np.stack(np.meshgrid(*[np.arange(-int(k), int(k) + 1) for k in reach], indexing="ij"),
                         axis=-1).reshape(-1, 3)
            SH = w * self.L                                             # box translations of the partner
            B = _plane_basis(n1)
            SHB = SH @ B.T
            P1 = [p @ B.T for p in polys1]
            lo1, hi1 = np.min([p.min(axis=0) for p in P1], axis=0), np.max([p.max(axis=0) for p in P1], axis=0)
            P2: dict = {}
            cand: list[tuple[float, int, int]] = []
            for j in partners:
                P2[j] = [p @ B.T for p in recs[j][3]]
                lo2, hi2 = np.min([p.min(axis=0) for p in P2[j]], axis=0), np.max([p.max(axis=0) for p in P2[j]], axis=0)
                gap = (t1 + T[j] + SH @ N[j]) / d                       # t of record j moved by v: T_j + n_j . v
                ok = gap > 1e-6 if max_gap is None else (gap > 1e-6) & (gap <= max_gap)
                ok &= ((lo2 + SHB < hi1) & (hi2 + SHB > lo1)).all(axis=1)    # bounding boxes overlap in projection
                cand.extend((float(gap[k]), j, int(k)) for k in np.nonzero(ok)[0])
            cand.sort()
            best = None
            for gap, j, k in cand:
                if best is not None and gap > best[1] + 1e-6:
                    break                                               # past the nearest gap: coplanar candidates done
                area = sum(_convex_overlap_area(a, b + SHB[k]) for a in P1 for b in P2[j])
                if area > OVERLAP_MIN_A2:
                    s = int(round(gap + 0.5 * (d1 + recs[j][2])))
                    if best is None or s < best[0]:
                        best = (s, gap, j)
            if best is not None:
                # one lamella is found from both of its faces, and through every box image of the
                # partner that carries the same plane: key = the two planes and their distance
                pairs[(min(i, best[2]), max(i, best[2]), round(best[1], 6))] = best[0]
        return [pairs[key] for key in sorted(pairs)]

    def domain_separations(self) -> list[int]:
        """Mirror-layer separations of the CRYSTAL DOMAINS (not of the pieces): a domain that a box face
        cuts into several pieces is measured once, between the coherent planes that bound it.  A piece
        that is its own domain gives exactly :meth:`piece_separations`; a merged domain collects the
        coherent faces of all its pieces in the domain frame and pairs every face with the nearest
        antiparallel face that overlaps it in projection (:meth:`_domain_pair_separations`)."""
        label, off = self.crystal_domains()
        groups: dict[int, list[int]] = {}
        for pid in sorted(self.pieces):
            groups.setdefault(label[pid], []).append(pid)
        out: list[int] = []
        for members in groups.values():
            if len(members) == 1:
                out.extend(self.piece_separations(self._plane_records(members[0], None, set(), [])))
                continue
            faces: list[tuple] = []
            for pid in members:
                shift = off[pid] * self.L
                faces.extend((n_out, q + float(n_out @ shift), dl, poly + shift)
                             for n_out, q, dl, poly in self._plane_faces(pid, None, set(), []))
            out.extend(self._domain_pair_separations(faces))
        return out

    def _contact_perfect(self, c: Contact, extra: dict | None = None) -> bool:
        """``identity_class == 'perfect'`` of a contact (same orientation, lattice-continuous), evaluated once."""
        if c.perfect is None:
            pa, pb = self._look(extra, c.a), self._look(extra, c.b)
            c.perfect = bool(xtal.pair_flags(pa.R[None], pb.R[None])[2][0]
                             and self.identity_class(pa, pb, c) == "perfect")
        return c.perfect

    def _stack_ok(self, added: list[Contact], extra: dict, removed: list[int]) -> bool:
        """Mirror-layer separation s >= s_min of what the split leaves behind.  (1) every piece touched by a
        new coherent contact that is bounded by two parallel coherent planes (the piece-level rule); (2) every
        crystal DOMAIN that the split touches and that holds several pieces, i.e. pieces joined by perfect
        contacts, measured exactly as the final audit (gate G29) measures it
        (:meth:`_domain_pair_separations`): a split that leaves a thin crystal slab between two twin planes
        through a perfect contact (two matrix pieces of one crystal) is refused here, not after the build."""
        touched = sorted({p for c in added if c.coh for p in (c.a, c.b)})
        rem = set(removed)
        for pid in touched:
            recs = self._plane_records(pid, extra, rem, added)
            if any(s < self.P.s_min for s in self.piece_separations(recs)):
                return False
        return self._domains_stack_ok(added, extra, rem)

    def _domains_stack_ok(self, added: list[Contact], extra: dict, rem: set) -> bool:
        """Domain-level separation check of the plan (see :meth:`_stack_ok`).  A domain is a set of pieces
        joined by perfect contacts; only the domains with a piece at an added contact change, and a piece
        without a perfect contact is a domain of its own (covered by the piece-level rule).  The spanning
        tree grown here has another root than the one of :meth:`crystal_domains`; the pair search reaches every
        box translation that a partner within ``s_min + 1`` layers needs in ANY frame, so both measure the same
        violations (:meth:`_domain_pair_separations`)."""
        def contacts_of(pid):
            cs = [self.contacts[cid] for cid in self.pc.get(pid, ()) if cid not in rem]
            return cs + [c for c in added if pid in (c.a, c.b)]

        done: set = set()
        for root in sorted({p for c in added for p in (c.a, c.b)}):
            if root in done:
                continue
            off = {root: np.zeros(3, dtype=np.int64)}
            queue = [root]
            for u in queue:
                for c in contacts_of(u):
                    if not self._contact_perfect(c, extra):
                        continue
                    k = np.rint(c.s / self.L).astype(np.int64)         # x_a = y_b + s
                    v, dk = (c.b, k) if c.a == u else (c.a, -k)
                    if v not in off:
                        off[v] = off[u] + dk
                        queue.append(v)
            done.update(off)
            if len(off) == 1:
                continue
            faces: list[tuple] = []
            for pid, o in off.items():
                shift = o * self.L
                faces.extend((n_out, q + float(n_out @ shift), dl, poly + shift)
                             for n_out, q, dl, poly in self._plane_faces(pid, extra, rem, added))
            if any(s < self.P.s_min
                   for s in self._domain_pair_separations(faces, max_gap=self.P.s_min + 1.0)):
                return False
        return True

    # -- planning ---------------------------------------------------------
    def plan_split(self, X: Piece, k: int, sign: int, ms: list[int],
                   ups: tuple = (0, 0)) -> tuple[Plan | None, str]:
        """Plan the split of X with variant ``k``, ``sign``, integer layer indices ``ms``
        (one plane for 'bsp', two for 'lamella') and mirror parities ``ups``."""
        d = self.fcc.d111
        v = xtal.VARIANTS[k]
        n = sign * (X.R @ v)
        n /= np.linalg.norm(n)
        qs = [float(n @ X.c + (m + 0.5) * d) for m in ms]
        RT = X.R @ xtal.rot180(v)
        geoms, rest, cuts = [], X.faces, []
        for q in qs:
            res = clip_piece(rest, n, q)
            if res is None:
                return None, "degenerate"
            nf, pf, cut = res
            geoms.append(nf)
            cuts.append(cut)
            rest = pf
        geoms.append(rest)
        mm = [m + u for m, u in zip(ms, ups, strict=True)]
        if len(ms) == 1:
            specs = [(X.R, X.c, X.gen), (RT, X.c + 2 * mm[0] * d * n, X.gen + 1)]
        else:
            specs = [(X.R, X.c, X.gen), (RT, X.c + 2 * mm[0] * d * n, X.gen + 1),
                     (X.R, X.c + 2 * (mm[1] - mm[0]) * d * n, X.gen)]
        pcs = []
        ext_layers = []
        for i, (faces, (R, c, g)) in enumerate(zip(geoms, specs, strict=True)):
            Pc = Piece(self.next_pid + i, X.trd, R, c, g, faces)
            lo, hi = Pc.extent(n)
            ext_layers.append((hi - lo) / d)
            if Pc.vol < self.P.min_piece_volume:
                return None, "volume"
            if hi - lo < self.P.m_min * d - 1e-6:
                return None, "thickness"
            Pc.parent, Pc.role, Pc.n_split = X.pid, ("near", "twin", "far")[i], n.copy()
            Pc.kc = int(k)
            Pc.depth = X.depth + 1
            Pc.hs = list(X.hs)
            if i > 0:                                   # above plane i-1: n.x > q_{i-1}
                Pc.hs.append((-n, -qs[i - 1], True))
            if i < len(qs):                             # at/below plane i:  n.x <= q_i
                Pc.hs.append((n.copy(), qs[i], False))
            pcs.append(Pc)
        new_ids = [p.pid for p in pcs]
        added: list[Contact] = []
        removed: list[int] = []
        dA_tot = dA_coh = dA_s9 = 0.0
        for i, cut in enumerate(cuts):
            added.append(Contact(a=new_ids[i], b=new_ids[i + 1], s=np.zeros(3), poly=cut,
                                 n=n.copy(), kind="split"))
        for cid in sorted(self.pc[X.pid]):
            c = self.contacts[cid]
            removed.append(cid)
            dA_tot -= c.area
            dA_coh -= c.area if c.coh else 0.0
            dA_s9 -= c.area if c.s9 else 0.0
            out = [(c.a, c.b, c.poly)]
            if c.a == X.pid:
                out = [(new_ids[r], b, pp) for (_a, b, poly) in out
                       for r, pp in split_regions(poly, n, qs)]
            if c.b == X.pid:
                qb = [q + float(n @ c.s) for q in qs]
                out = [(a, new_ids[r], pp) for (a, _b, poly) in out
                       for r, pp in split_regions(poly, n, qb)]
            for (a, b, pp) in out:
                added.append(Contact(a=a, b=b, s=c.s, poly=pp, n=c.n, kind=c.kind))
        extra = {p.pid: p for p in pcs}
        for c in added:
            c.area = poly_area(c.poly)
        self._flags(added, extra)
        bad = self._gate(added, extra, removed)
        if bad:
            return None, bad
        for c in added:
            dA_tot += c.area
            dA_coh += c.area if c.coh else 0.0
            dA_s9 += c.area if c.s9 else 0.0
        info = dict(trd=X.trd, k=k, sign=sign, ms=list(ms), ups=list(ups), gen=X.gen,
                    n=n, qs=qs, cut_area=[poly_area(c) for c in cuts],
                    thick_layers=(ms[1] - ms[0]) if len(ms) == 2 else None,
                    mirror_sep=(mirror_separation(ms, ups) if len(ms) == 2 else None),
                    extent_layers=ext_layers, min_extent_layers=min(ext_layers))
        return Plan(X.pid, pcs, removed, added, dA_tot, dA_coh, dA_s9, info), ""

    def commit(self, plan: Plan) -> None:
        for cid in plan.removed:
            c = self.contacts.pop(cid)
            self.pc[c.a].discard(cid)
            self.pc[c.b].discard(cid)
        del self.pieces[plan.parent]
        del self.pc[plan.parent]
        for p in plan.pieces:
            assert p.pid == self.next_pid
            self.pieces[p.pid] = p
            self.pc[p.pid] = set()
            self.next_pid += 1
        for c in plan.added:
            c.cid = self.next_cid
            self.next_cid += 1
            self.contacts[c.cid] = c
            self.pc[c.a].add(c.cid)
            self.pc[c.b].add(c.cid)
        self.A_tot += plan.dA_tot
        self.A_coh += plan.dA_coh
        self.A_s9 += plan.dA_s9
        self.A_split_created += sum(plan.info["cut_area"])
        rec = dict(plan.info)
        rec.update(parent=plan.parent, children=[p.pid for p in plan.pieces],
                   f3_after=self.f3, f9_after=self.f9, n_pieces=len(self.pieces))
        self.splits.append(rec)

    def wedge_ok(self, plan: Plan) -> bool:
        """Optional R1 chord rule (see :mod:`.wedge`)."""
        from grainsmith.tessellation.twins import wedge
        return wedge.wedge_ok(self, plan)

    # -- accessors for the control layer ----------------------------------
    def new_f3_f9(self, plan: Plan) -> tuple[float, float]:
        A = self.A_tot + plan.dA_tot
        return (self.A_coh + plan.dA_coh) / A, (self.A_s9 + plan.dA_s9) / A

    def recompute_areas(self) -> tuple[float, float, float]:
        A = sum(c.area for c in self.contacts.values())
        return (A, sum(c.area for c in self.contacts.values() if c.coh),
                sum(c.area for c in self.contacts.values() if c.s9))

    def geometry_hash(self) -> str:
        """sha256 (16 hex) of the final geometry: pieces, orientations, origins, faces."""
        h = hashlib.sha256()
        for pid in sorted(self.pieces):
            p = self.pieces[pid]
            h.update(np.array([p.pid, p.trd, p.gen], dtype=np.int64).tobytes())
            h.update(p.R.tobytes())
            h.update(p.c.tobytes())
            for f in p.faces:
                h.update(f.poly.tobytes())
        return h.hexdigest()[:16]


def _admissible_pair(r: int, lo: int, hi: int, m_min: int) -> tuple[int, int]:
    """The r-th layer pair (m1, m2) of the admissible set, in lexicographic order.

    Admissible set A = {(m1, m2) integer : lo <= m1, m1 + m_min <= m2 <= hi}.  With
    N = hi - lo and K = N - m_min + 1 the row m1 = lo + i holds K - i pairs
    (m2 = m1 + m_min + j, 0 <= j < K - i), so |A| = K (K + 1) / 2.  The map
    r -> (m1, m2) walks the rows and is a bijection [0, |A|) -> A.  Inputs and
    outputs are layer indices (dimensionless integers); 0 <= r < |A| is assumed.
    Elementary counting, no external source."""
    row = hi - lo - m_min + 1
    m1 = lo
    while r >= row:
        r -= row
        row -= 1
        m1 += 1
    return m1, m1 + m_min + r


def interval_draws(rng: np.random.Generator, lo: int, hi: int, t: int | None,
                   m_min: int) -> list[int] | None:
    """Layer indices (m1, m2) of a lamella: m2 - m1 = t (given), or, without a
    thickness law, uniform over the admissible pairs {lo <= m1, m1 + m_min <= m2 <= hi}
    (one integer draw, see :func:`_admissible_pair`; the thickness t = m2 - m1 then has
    P(t) = (N - t + 1) / |A| for N = hi - lo).  None if the admissible window is too
    small."""
    if t is not None:
        if hi - lo < t:
            return None
        m1 = int(rng.integers(lo, hi - t + 1))
        return [m1, m1 + t]
    n = hi - lo
    if n < m_min:
        return None
    k = n - m_min + 1
    m1, m2 = _admissible_pair(int(rng.integers(0, k * (k + 1) // 2)), lo, hi, m_min)
    return [int(m1), int(m2)]


__all__ = ["Contact", "Envelope", "FaceN", "Plan", "TwinEngine", "REASONS",
           "interval_draws", "m_range", "mirror_separation", "mirror_side"]
