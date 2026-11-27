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
        for O in xtal.CUBIC_O:
            if np.abs(RT @ O - Rb).max() < 1e-8:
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
    def identity_class(self, pa: Piece, pb: Piece, c: Contact) -> str:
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
        if ident.any():
            if self.P.identity_gate == "reject":
                return "identity"
            for c in added:
                if not ident[keys[(c.a, c.b)]]:
                    continue
                cl = self.identity_class(self._look(extra, c.a), self._look(extra, c.b), c)
                if cl not in ("perfect", "inherited"):
                    return "identity"
        if any(c.reg_fail for c in added):
            return "registry"
        if not self._stack_ok(added, extra, removed):
            return "stack"
        return ""

    def _plane_records(self, pid: int, extra: dict | None, removed: set,
                       added: list[Contact]):
        """Coherent planes bounding piece ``pid``: (n_out, t, delta_out) with the plane at
        ``n_out . x = t`` and the mirror layer at ``t + delta_out d111/2`` along n_out."""
        recs = []
        cons = [self.contacts[cid] for cid in self.pc.get(pid, ()) if cid not in removed]
        cons += [c for c in added if pid in (c.a, c.b)]
        for c in cons:
            if not c.coh:
                continue
            q = float(np.mean(c.poly @ c.n))
            if c.a == pid:
                recs.append((c.n, q, c.delta))
            if c.b == pid:
                recs.append((-c.n, -(q - float(c.n @ c.s)), -c.delta))
        return recs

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

    def _stack_ok(self, added: list[Contact], extra: dict, removed: list[int]) -> bool:
        """Mirror-layer separation s >= s_min for every piece touched by a new coherent
        contact that is bounded by two parallel coherent planes."""
        touched = sorted({p for c in added if c.coh for p in (c.a, c.b)})
        rem = set(removed)
        for pid in touched:
            recs = self._plane_records(pid, extra, rem, added)
            if any(s < self.P.s_min for s in self.piece_separations(recs)):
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
            h.update(np.int64([p.pid, p.trd, p.gen]).tobytes())
            h.update(p.R.tobytes())
            h.update(p.c.tobytes())
            for f in p.faces:
                h.update(f.poly.tobytes())
        return h.hexdigest()[:16]


def interval_draws(rng: np.random.Generator, lo: int, hi: int, t: int | None,
                   m_min: int) -> list[int] | None:
    """Layer indices (m1, m2) of a lamella: m2 - m1 = t (given) or uniform with
    m2 - m1 >= m_min.  None if the admissible window is too small."""
    if t is not None:
        if hi - lo < t:
            return None
        m1 = int(rng.integers(lo, hi - t + 1))
        return [m1, m1 + t]
    if hi - lo < m_min:
        return None
    m1 = int(rng.integers(lo, hi - m_min + 1))
    m2 = int(rng.integers(m1 + m_min, hi + 1))
    return [m1, m2]


__all__ = ["Contact", "Envelope", "FaceN", "Plan", "TwinEngine", "REASONS",
           "interval_draws", "m_range", "mirror_separation", "mirror_side"]
