"""Diagnostics of the coherent-twin construction (exact polytope path).

Every quantity is re-measured from the finished geometry / contact table rather than read
from the construction bookkeeping, so a defect in the bookkeeping cannot hide in the
report (the same principle as gates G7/G11).

Contents
--------
* ``selfjoin_fields``  -- the self-join (TRD touches its own periodic image) diagnostic of
  the UNTWINNED tessellation: a grain that touches its own periodic image is joined to
  itself across the face by a box vector ``s``; its lattice is generally not periodic with
  the box, so the join is a rigid-translation boundary of misfit
  ``eps0 = s - (nearest lattice vector of R a FCC)``, |eps0| <= a/2.  This artefact exists in
  the untwinned model too; twinning can only inherit it.  Levels: OK (no self-touching
  TRD), INFO (own-image area share <= 2e-3 = the f3 stop tolerance: the artefact cannot
  move f3 by more than the controlled resolution), WARN (> 2e-3), SEVERE (WARN and the
  self-touching TRDs hold >= 50 % of the volume).
* ``composition``      -- Sigma3^n composition of the final boundary network (area shares
  by boundary type; strict f3/f9/f27a/f27b from the EXACT CSL rotations, Sigma9 uses
  arccos(7/9) = 38.9424 deg, all angles via atan2).
* ``triple_lines`` / ``junction_stats`` -- exact triple lines, J0..J3 (number of CSL-special
  boundaries meeting at a line) and the CSL product-rule check (Sigma_a Sigma_b = m^2
  Sigma_c).  A line where four or more grains meet (two boundary planes crossing) is one physical
  line (counted in ``n_lines``, reported as ``n_multi`` when present) and no triple junction: it is
  not binned in J0..J3 and not tested against the product rule.  A kink of the boundary between two
  grains (a piece whose two contacts lead to the periodic images of one neighbour, or to itself) is no
  line at all: three different grains are needed.
* ``audit``            -- independent gate re-measurement (registry, thickness, identity,
  closure) used by gates G27-G30.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

from grainsmith.tessellation.twins import crystallography as xtal
from grainsmith.tessellation.twins.engine import TwinEngine, mirror_side
from grainsmith.tessellation.twins.params import ETA_CAPACITY

TOL_F3_SELFJOIN: float = 2.0e-3
VOL_SEVERE: float = 0.5
EPS_NEAR_FRAC: float = 0.15          # |eps0| < 0.15 d_nn = (1 - 0.85) d_nn: no bond-length overlap

DHAT_R = (0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.22, 0.24, 0.26, 0.28, 0.3,
          0.32, 0.34, 0.36, 0.38, 0.4, 0.42, 0.44, 0.46, 0.48, 0.5, 0.52, 0.54, 0.56, 0.58, 0.6,
          0.62, 0.64, 0.66, 0.68, 0.7)
DHAT_D = (0.00094, 0.002936, 0.003802, 0.002499, 0.004171, 0.004998, 0.00822, 0.026582, 0.062073, 0.058547, 0.069721, 0.066888, 0.082449, 0.083311, 0.086533, 0.083302, 0.095684, 0.093661, 0.097758, 0.09357, 0.101136, 0.096615, 0.086043, 0.093553, 0.10069, 0.09312, 0.098256, 0.091933, 0.095541, 0.100244, 0.10166, 0.095636, 0.104449, 0.094172, 0.098317)
"""Atoms deleted per A^2 of a rigid-translation interface, Dhat(r), r = |eps|/d_nn.
Source: self-join atomistic study (local validation tooling, not published with this repository;
experiment 'shell': mean over random face orientation, eps direction and plane offset; 0.85 d_nn
cutoff, Cu).
Used only for the PREDICTED deleted-atom fraction ``selfjoin_f_del_pred``.  The table is a
density per area measured on the Cu lattice (``DHAT_A_REF``); ``dhat`` rescales it to the lattice
parameter of the run."""
DHAT_A_REF: float = 3.615                # lattice parameter (A) of the study behind DHAT_D


def dhat(r, a: float = DHAT_A_REF):
    """Dhat(r) for lattice parameter ``a`` (atoms per A^2).  The study fixes r = |eps|/d_nn and the cutoff
    in units of d_nn, so the only length is ``a``: scaling the structure by s scales the area by s^2 and
    keeps the number of deleted atoms, hence Dhat falls as 1/s^2."""
    return np.interp(r, np.r_[0.0, DHAT_R], np.r_[0.0, DHAT_D]) * (DHAT_A_REF / a) ** 2


# ---------------------------------------------------------------------------
# self-join diagnostic (untwinned tessellation)
# ---------------------------------------------------------------------------
def selfjoin_level(area_share: float, vol_share: float, n_trd: int) -> str:
    if n_trd == 0:
        return "OK"
    if area_share <= TOL_F3_SELFJOIN:
        return "INFO"
    return "SEVERE" if vol_share >= VOL_SEVERE else "WARN"


def selfjoin_fields(eng: TwinEngine, trd_volumes: np.ndarray) -> dict:
    """Self-join fields of the UNTWINNED tessellation (call before ``build``)."""
    a, d_nn = eng.P.a, eng.fcc.d_nn
    V = float(np.prod(eng.L))
    N = len(eng.envs)
    cs = [c for c in eng.contacts.values() if c.a == c.b]
    A_env = float(sum(c.area for c in eng.contacts.values()))
    rho = 4.0 / a ** 3
    out = dict(selfjoin_n_trd=0, selfjoin_n_trd_frac=0.0, selfjoin_vol_share=0.0,
               selfjoin_area_share=0.0, selfjoin_n_faces=len(cs),
               selfjoin_eps0_aw=0.0, selfjoin_eps0_normal_aw=0.0,
               selfjoin_eps0_inplane_aw=0.0, selfjoin_eps0_aw_dnn=0.0,
               selfjoin_eps0_max=0.0, selfjoin_area_share_nearcommensurate=0.0,
               selfjoin_f_del_pred=0.0, selfjoin_f3_bound=0.0, selfjoin_level="OK")
    if not cs:
        return out
    area = np.array([c.area for c in cs])
    n = np.array([c.n for c in cs])
    eps = np.array([xtal.misfit_vector_lab(eng.R_parent[c.a], c.s, a) for c in cs])
    e = np.linalg.norm(eps, axis=1)
    en = np.abs(np.einsum("ij,ij->i", eps, n))
    et = np.sqrt(np.maximum(e ** 2 - en ** 2, 0.0))
    w = area / area.sum()
    trds = sorted({int(c.a) for c in cs})
    share = float(area.sum() / A_env)
    vs = float(np.sum(np.asarray(trd_volumes)[trds]) / np.sum(trd_volumes))
    out.update(
        selfjoin_n_trd=len(trds), selfjoin_n_trd_frac=len(trds) / N,
        selfjoin_vol_share=vs, selfjoin_area_share=share,
        selfjoin_eps0_aw=float((w * e).sum()), selfjoin_eps0_normal_aw=float((w * en).sum()),
        selfjoin_eps0_inplane_aw=float((w * et).sum()),
        selfjoin_eps0_aw_dnn=float((w * e).sum() / d_nn), selfjoin_eps0_max=float(e.max()),
        selfjoin_area_share_nearcommensurate=float(w[e < EPS_NEAR_FRAC * d_nn].sum()),
        selfjoin_f_del_pred=float((area * dhat(e / d_nn, a)).sum() / (V * rho)),
        selfjoin_f3_bound=share, selfjoin_level=selfjoin_level(share, vs, len(trds)))
    return out


# ---------------------------------------------------------------------------
# composition of the final boundary network
# ---------------------------------------------------------------------------
def composition(res) -> dict:
    """Area shares of the final network by boundary type and the strict Sigma3^n family."""
    ct = res.contacts
    area, lab = ct["area"], ct["label"]
    tot = float(area.sum())
    out = {"area_total_A2": tot}
    for t in ("coherent_twin", "incoherent_S3", "S9", "S27a", "S27b", "own_image", "random",
              "identity_perfect", "identity_inherited", "identity_new_misfit"):
        out[f"share_{t}"] = float(area[lab == t].sum() / tot) if tot else 0.0
    code = ct["strict_code"]
    for key in xtal.FAMILY:
        k = xtal.KEYS.index(key)
        out[f"strict_f{key}"] = float(area[code == k].sum() / tot) if tot else 0.0
    interface = tot - float(area[lab == "identity_perfect"].sum())
    out["f3_interface"] = float(area[lab == "coherent_twin"].sum() / interface) if interface else 0.0
    out["share_coherent_of_strict_S3"] = (
        float(area[lab == "coherent_twin"].sum() / area[ct["s3"]].sum())
        if area[ct["s3"]].sum() > 0 else float("nan"))
    return out


# ---------------------------------------------------------------------------
# triple lines
# ---------------------------------------------------------------------------
def _shift_key(s, L):
    return tuple(int(v) for v in np.round(np.asarray(s) / L))


def _piece_surface_entries(eng: TwinEngine):
    L = eng.L
    ent: dict[int, list] = {pid: [] for pid in eng.pieces}
    for cid in sorted(eng.contacts):
        c = eng.contacts[cid]
        k = _shift_key(c.s, L)
        ent[c.a].append((c.poly, (c.b, k), cid))
        ent[c.b].append((c.poly - c.s, (c.a, tuple(-v for v in k)), cid))
    return ent


def _views_of_piece(pid, entries, tol_perp=1e-5, tol_len=1e-5):
    """Surface segments of piece ``pid`` where two different neighbour identities meet."""
    a0_list, a1_list, own_list = [], [], []
    for ei, (poly, _key, _cid) in enumerate(entries):
        P = np.asarray(poly)
        a0_list.append(P)
        a1_list.append(np.roll(P, -1, axis=0))
        own_list.extend([ei] * len(P))
    if not a0_list:
        return []
    A0 = np.vstack(a0_list)
    A1 = np.vstack(a1_list)
    own = np.array(own_list)
    d = A1 - A0
    ln = np.linalg.norm(d, axis=1)
    ok = ln > tol_len
    u = np.where(ok[:, None], d / np.where(ok, ln, 1.0)[:, None], 0.0)
    rel0 = A0[None, :, :] - A0[:, None, :]
    rel1 = A1[None, :, :] - A0[:, None, :]
    ue = u[:, None, :]
    perp0 = np.linalg.norm(np.cross(ue, rel0), axis=2)
    perp1 = np.linalg.norm(np.cross(ue, rel1), axis=2)
    s0 = np.einsum("efi,efi->ef", np.broadcast_to(ue, rel0.shape), rel0)
    s1 = np.einsum("efi,efi->ef", np.broadcast_to(ue, rel1.shape), rel1)
    lo = np.maximum(0.0, np.minimum(s0, s1))
    hi = np.minimum(ln[:, None], np.maximum(s0, s1))
    m = ((perp0 < tol_perp) & (perp1 < tol_perp) & ((hi - lo) > tol_len)
         & ok[:, None] & ok[None, :])
    m &= own[:, None] < own[None, :]
    out = []
    for e, f in zip(*np.nonzero(m), strict=True):
        ka, kb = entries[own[e]][1], entries[own[f]][1]
        if ka == kb:
            continue
        p0 = A0[e] + lo[e, f] * u[e]
        p1 = A0[e] + hi[e, f] * u[e]
        out.append((pid, ka, kb, p0, p1))
    return out


def _merge_segments(segs, tol=1e-4):
    n = len(segs)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    dirs = [(p1 - p0) / np.linalg.norm(p1 - p0) for p0, p1 in segs]

    def dist_pt_seg(p, a, b):
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        return np.linalg.norm(p - (a + t * (b - a)))
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(np.cross(dirs[i], dirs[j])) > 1e-6:
                continue
            a0, a1 = segs[i]
            b0, b1 = segs[j]
            if min(dist_pt_seg(a0, b0, b1), dist_pt_seg(a1, b0, b1),
                   dist_pt_seg(b0, a0, a1), dist_pt_seg(b1, a0, a1)) < tol:
                parent[find(i)] = find(j)
    roots: dict = {}
    for i in range(n):
        roots.setdefault(find(i), []).append(i)
    tot = 0.0
    for idx in roots.values():
        pts = np.array([segs[i][k] for i in idx for k in (0, 1)])
        t = pts @ dirs[idx[0]]
        tot += float(t.max() - t.min())
    return len(roots), tot


_SHIFTS27 = np.array([(i, j, k) for i in (0, -1, 1) for j in (0, -1, 1) for k in (0, -1, 1)],
                     dtype=np.float64)   # (0, 0, 0) first


def _pt_seg_dist(P, S0, S1):
    """Distance of points ``P`` to the segments ``S0 S1`` (broadcast over leading axes)."""
    v = S1 - S0
    t = np.clip(((P - S0) * v).sum(-1) / np.maximum((v * v).sum(-1), 1e-300), 0.0, 1.0)
    return np.linalg.norm(P - (S0 + t[..., None] * v), axis=-1)


def _loop_period(u: np.ndarray, L: np.ndarray, max_multiple: int = 24) -> float | None:
    """Length of the closed line with unit direction ``u`` on the torus ``R^3 / L Z^3``: the smallest ``P``
    with ``P u`` a vector of ``L Z^3`` (``P = |k * L|``, ``k`` the primitive integer vector parallel to
    ``u / L``).  ``None`` if the direction does not close within ``max_multiple`` box vectors (an open line)."""
    r = np.asarray(u, dtype=np.float64) / np.asarray(L, dtype=np.float64)
    q = r / np.abs(r).max()
    for m in range(1, max_multiple + 1):
        k = m * q
        if np.abs(k - np.rint(k)).max() < 1e-6 * m:
            return float(np.linalg.norm(np.rint(k) * L))
    return None


def _circle_measure(iv: list, period: float) -> float:
    """Length of the union of the intervals ``(lo, hi)`` of a covering line on the loop ``R / period Z``."""
    parts = []
    for lo, hi in iv:
        if hi - lo >= period:
            return period
        a = lo - np.floor(lo / period) * period
        b = a + (hi - lo)
        parts.extend([(a, b)] if b <= period else [(a, period), (0.0, b - period)])
    parts.sort()
    tot, (lo, hi) = 0.0, parts[0]
    for a, b in parts[1:]:
        if a > hi:
            tot += hi - lo
            lo, hi = a, b
        else:
            hi = max(hi, b)
    return float(min(tot + hi - lo, period))


def _torus_components(segs, L, tol: float = 1e-4, tags=None) -> list[tuple[list[int], float]]:
    """Lines formed by ``segs`` on the torus ``R^3 / L Z^3``: ``[(member segment indices, length), ...]``.

    Collinear segments that overlap or touch -- in the same frame or through a box translation -- are one
    line; the views of one physical line from its different grains overlap exactly and count once.  A line
    that leaves the box through a face and re-enters through the opposite one is one line.  The length of a
    line is the length of the union of its segments ON THE LINE: the segments of a component are placed in
    one frame through a spanning tree and their union is taken there; a closed line (a direction that closes
    on the box, :func:`_loop_period`) is a loop ``R / P Z``, so views that overlap around the loop are folded
    onto it and the length never exceeds the period.

    ``tags`` (one hashable tuple of grain ids per segment) separates lines that merely touch end to end:
    segments with different tags are linked only if they share two grains (the four views of one line where
    four grains meet carry four different triples) AND overlap with positive length; segments with equal
    tags are linked as above."""
    n = len(segs)
    A0 = np.array([s[0] for s in segs], dtype=np.float64)
    A1 = np.array([s[1] for s in segs], dtype=np.float64)
    sh = np.floor(0.5 * (A0 + A1) / L)                      # canonical image: midpoint in [0, L)^3
    A0, A1 = A0 - sh * L, A1 - sh * L
    u = A1 - A0
    seg_len = np.linalg.norm(u, axis=1)
    u /= seg_len[:, None]
    cand_of = None
    if tags is not None:
        tid_of: dict = {}
        tid = np.array([tid_of.setdefault(t, len(tid_of)) for t in tags])
        members: dict[int, list] = {}
        for i, t in enumerate(tid):
            members.setdefault(int(t), []).append(i)
        by_pair: dict = {}
        for t, k in tid_of.items():
            ids = sorted(set(t))
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    by_pair.setdefault((ids[x], ids[y]), set()).add(k)
        cand_of = {}
        for t, k in tid_of.items():
            ids = sorted(set(t))
            ks = {k}
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    ks |= by_pair[(ids[x], ids[y])]
            cand_of[k] = np.array(sorted(i for kk in ks for i in members[kk]), dtype=int)
    link: dict[int, list] = {i: [] for i in range(n)}
    for i in range(n):
        if cand_of is None:
            par = np.nonzero(np.linalg.norm(np.cross(u[i], u), axis=1) < 1e-6)[0]
        else:
            c = cand_of[int(tid[i])]
            c = c[c > i]
            par = c[np.linalg.norm(np.cross(u[i], u[c]), axis=1) < 1e-6]
        par = par[par > i]
        if not len(par):
            continue
        B0 = A0[par][None] + _SHIFTS27[:, None, :] * L          # (27, m, 3): segments j shifted by t
        B1 = A1[par][None] + _SHIFTS27[:, None, :] * L
        d = np.minimum.reduce([_pt_seg_dist(A0[i], B0, B1), _pt_seg_dist(A1[i], B0, B1),
                               _pt_seg_dist(B0, A0[i], A1[i]), _pt_seg_dist(B1, A0[i], A1[i])])
        hit = d < tol
        for jj, j in enumerate(par):
            ts = np.nonzero(hit[:, jj])[0]
            if tags is not None and tags[i] != tags[int(j)]:    # different grain triples: overlap, not contact
                x0, x1 = ((B0[ts, jj] - A0[i]) @ u[i]), ((B1[ts, jj] - A0[i]) @ u[i])
                over = np.minimum(seg_len[i], np.maximum(x0, x1)) - np.maximum(0.0, np.minimum(x0, x1))
                ts = ts[over > tol]
            if len(ts):                                     # shift 0 first: overlapping views stay in place
                link[i].append((int(j), _SHIFTS27[ts[0]]))
                link[int(j)].append((i, -_SHIFTS27[ts[0]]))
    seen = np.zeros(n, dtype=bool)
    out = []
    for root in range(n):
        if seen[root]:
            continue
        seen[root] = True
        place = {root: np.zeros(3)}
        queue = [root]
        for i in queue:
            for j, t in link[i]:
                if not seen[j]:
                    seen[j] = True
                    place[j] = place[i] + t                  # segment j sits at A_j + (place_j) L in the root frame
                    queue.append(j)
        o = A0[root]
        iv = sorted((min(((A0[i] + place[i] * L - o) @ u[root]), ((A1[i] + place[i] * L - o) @ u[root])),
                     max(((A0[i] + place[i] * L - o) @ u[root]), ((A1[i] + place[i] * L - o) @ u[root])))
                    for i in queue)
        tot, (lo, hi) = 0.0, iv[0]
        for a, b in iv[1:]:
            if a > hi + tol:
                tot += hi - lo
                lo, hi = a, b
            else:
                hi = max(hi, b)
        total = float(tot + hi - lo)
        period = _loop_period(u[root], L)
        if period is not None and max(b for _a, b in iv) - iv[0][0] > period:
            total = _circle_measure(iv, period)             # the line closes on itself: fold onto the loop
        out.append((queue, total))
    return out


def _merge_segments_torus(segs, L, tol: float = 1e-4) -> list[float]:
    """Lengths of the lines formed by ``segs`` on the torus ``R^3 / L Z^3`` (:func:`_torus_components`)."""
    return [length for _members, length in _torus_components(segs, L, tol)]


def _triple_lines_of_domains(eng: TwinEngine, ghost: set) -> dict:
    """Lines of the CRYSTAL DOMAINS of an engine whose pieces are joined by perfect contacts.

    Pieces of one domain (a periodic box face cuts a crystal into several pieces) are one grain: the
    perfect contacts between them are no boundary, a line that only separates two pieces of one domain
    is no line, and a physical line is counted once however many pieces see it (the views of its
    grains are merged on the torus).  A domain that is a single piece keeps the identity of the
    piece-level construction, ``(piece, image)``.

    Where four or more grains meet along one line (two boundary planes crossing) the views of its grains
    carry different grain triples; they are one physical line, with the true set of incident domains
    (``domains``) and the pairs of domains that really share a boundary there (``adjacent``: a 4-cycle for
    a crossing of two planes; all three pairs of a triple line), not one line per triple.  ``degree`` is the
    number of incident domains."""
    label, _off = eng.crystal_domains()
    size: dict[int, int] = {}
    for lb in label.values():
        size[lb] = size.get(lb, 0) + 1
    L = eng.L
    zero = (0, 0, 0)
    ent: dict[int, list] = {pid: [] for pid in eng.pieces}
    for cid in sorted(eng.contacts):
        if cid in ghost:
            continue
        c = eng.contacts[cid]
        k = _shift_key(c.s, L)
        la, lb = label[c.a], label[c.b]
        ent[c.a].append((c.poly, (lb, k if size[lb] == 1 else zero), cid))
        ent[c.b].append((c.poly - c.s, (la, tuple(-v for v in k) if size[la] == 1 else zero), cid))
    ids_v: list = []
    segs: list = []
    n_views = 0
    for pid, e in ent.items():
        for (_p, ka, kb, p0, p1) in _views_of_piece(pid, e):
            n_views += 1
            ids_v.append((label[pid], ka[0], kb[0]))
            segs.append((p0, p1))
    keys = [tuple(sorted(i)) for i in ids_v]
    first_ids: dict = {}
    for k, i in zip(keys, ids_v, strict=True):
        first_ids.setdefault(k, i)
    comps = _torus_components(segs, L, tags=keys) if segs else []
    comps.sort(key=lambda c: (keys[min(c[0])], min(c[0])))
    rows, lens, deg, doms, adj = [], [], [], [], []
    for members, length in comps:
        dset = sorted({d for i in members for d in keys[i]})
        pairs = sorted({tuple(sorted(p)) for i in members
                        for p in ((ids_v[i][0], ids_v[i][1]), (ids_v[i][0], ids_v[i][2]))})
        if len(dset) <= 3:                                  # a triple line (HEAD identity of its row)
            rows.append(first_ids[keys[min(members)]])
            deg.append(3)
            if len(dset) == 3:                              # three domains along one line share a boundary pairwise
                pairs = [(dset[0], dset[1]), (dset[0], dset[2]), (dset[1], dset[2])]
        else:
            rows.append(tuple(dset[:3]))
            deg.append(len(dset))
        lens.append(length)
        doms.append(tuple(dset))
        adj.append(pairs)
    arr = np.array(rows, dtype=int).reshape(-1, 3)
    m = len(arr)
    return dict(ids=arr, nlines_view=np.ones(m, dtype=int), weight=np.ones(m), length=np.array(lens),
                length_view=np.array(lens), n_views=n_views, n_lines=float(m),
                degree=np.array(deg, dtype=int), domains=doms, adjacent=adj, by_domain=True)


def _is_junction_view(view) -> bool:
    """A view is a piece of a junction line only if the piece and its two neighbours are three DIFFERENT pieces.
    Two contacts that lead to the two periodic images of one neighbour, or to the piece itself, bound a kink of
    the boundary between two grains."""
    pid, ka, kb, _p0, _p1 = view
    return len({pid, ka[0], kb[0]}) == 3


def triple_lines(eng: TwinEngine) -> dict:
    """All lines of the polyhedral microstructure where grains meet.

    Without perfect contacts the pieces are the grains: a line is seen once from each of its grains, so a triple
    line is seen three times and each merged view carries weight 1/3 (``length`` is the view length over three).
    A view whose two neighbours are not two other pieces (two images of one neighbour, or the piece itself) is a
    kink of a two-grain boundary and no line.  A line where four or more pieces meet (two boundary planes
    crossing, e.g. in a parent tessellation with coincident vertices) is one physical line, seen once from each of
    its pieces: it gets ONE row of weight 1 and its physical ``length`` (``degree`` = number of pieces, the true set
    in ``domains``, the pairs that share a boundary there in ``adjacent``), and ``length_view`` is the summed length
    of its views.  When pieces are joined by perfect contacts (the commensurate construction cuts one crystal at the
    periodic box faces, a split can join two pieces of one orientation) the lines of the crystal DOMAINS are
    returned instead, each counted once (:func:`_triple_lines_of_domains`, ``by_domain`` True).  Both
    branches return the same keys: ``ids`` (m, 3), ``weight``, ``length`` (physical length of every row, A),
    ``length_view``, ``nlines_view``, ``n_views``, ``n_lines``, ``degree`` (incident domains: 3 for a triple
    line), ``domains``, ``adjacent`` and ``by_domain``."""
    ghost = eng.perfect_contacts()
    if ghost:
        return _triple_lines_of_domains(eng, ghost)
    ent = _piece_surface_entries(eng)
    views: list[tuple] = []
    for pid, e in ent.items():
        views.extend(v for v in _views_of_piece(pid, e) if _is_junction_view(v))
    # lines seen from four or more pieces: the views of such a line carry different piece triples and overlap
    keys = [tuple(sorted((v[0], v[1][0], v[2][0]))) for v in views]
    comps = _torus_components([(v[3], v[4]) for v in views], eng.L, tags=keys) if views else []
    multi: list[tuple[list[int], float, list[int]]] = []
    in_multi: set[int] = set()
    for members, line_len in comps:
        dset = sorted({d for i in members for d in keys[i]})
        if len(dset) > 3:
            multi.append((members, line_len, dset))
            in_multi.update(members)
    groups: dict = {}
    for i, (pid, ka, kb, p0, p1) in enumerate(views):
        if i not in in_multi:
            groups.setdefault((pid, frozenset((ka, kb))), []).append((p0, p1))
    rows = []
    for (pid, pair), segs in groups.items():
        nlines, view_len = _merge_segments(segs)
        k = sorted(pair)
        rows.append((pid, k[0][0], k[1][0], nlines, view_len))
    arr = np.array(rows, dtype=float) if rows else np.zeros((0, 5))
    n_views = int(arr[:, 3].sum()) if len(arr) else 0
    n_lines = n_views / 3.0
    ids = arr[:, :3].astype(int).reshape(-1, 3)
    nlines_view = arr[:, 3].astype(int)
    weight = nlines_view / 3.0
    phys_len = arr[:, 4] / 3.0
    view_len_all = arr[:, 4]
    degree = np.full(len(ids), 3, dtype=int)
    domains = [tuple(sorted(set(r))) for r in ids.tolist()]
    adjacent = [sorted({tuple(sorted(p)) for p in ((a, b), (a, c), (b, c))}) for a, b, c in ids.tolist()]
    if multi:
        m_ids, m_len, m_view, m_deg, m_dom, m_adj = [], [], [], [], [], []
        for members, line_len, dset in multi:
            m_ids.append(tuple(dset[:3]))
            m_len.append(line_len)
            m_view.append(float(np.sum([np.linalg.norm(views[i][4] - views[i][3]) for i in members])))
            m_deg.append(len(dset))
            m_dom.append(tuple(dset))
            m_adj.append(sorted({tuple(sorted(p)) for i in members
                                 for p in ((views[i][0], views[i][1][0]), (views[i][0], views[i][2][0]))}))
            n_views += len(members)
        n_lines += len(multi)
        ids = np.vstack([ids, np.array(m_ids, dtype=int).reshape(-1, 3)])
        nlines_view = np.concatenate([nlines_view, np.ones(len(multi), dtype=int)])
        weight = np.concatenate([weight, np.ones(len(multi))])
        phys_len = np.concatenate([phys_len, m_len])
        view_len_all = np.concatenate([view_len_all, m_view])
        degree = np.concatenate([degree, m_deg])
        domains += m_dom
        adjacent += m_adj
    return dict(ids=ids, nlines_view=nlines_view, weight=weight, length=phys_len, length_view=view_len_all,
                n_views=n_views, n_lines=n_lines, degree=degree, domains=domains, adjacent=adjacent,
                by_domain=False)


def junction_stats(eng: TwinEngine, tl: dict) -> dict:
    """J0..J3 (number of Brandon-CSL-special boundaries at a line, full Sigma<=29 table) and
    the CSL product rule for lines whose three boundaries are all strict CSL."""
    c = xtal.classifier()
    ids = tl["ids"]
    w = tl["weight"]
    if len(ids) == 0:
        return dict(n_lines=0.0, J0=0.0, J1=0.0, J2=0.0, J3=0.0, strict_testable=0.0,
                    strict_violating=0.0, brandon_testable=0.0, brandon_violating=0.0)
    deg = np.asarray(tl.get("degree", np.full(len(ids), 3)))
    tri = np.nonzero(deg <= 3)[0]               # triple lines; lines of >= 4 grains are no triple junctions
    prs: dict = {}
    pair_set = set()
    for P, n1, n2 in ids[tri]:
        pair_set.update([(min(P, n1), max(P, n1)), (min(P, n2), max(P, n2)),
                         (min(n1, n2), max(n1, n2))])
    pairs = sorted(pair_set)
    if pairs:
        Ra = np.array([eng.pieces[a].R for a, _ in pairs])
        Rb = np.array([eng.pieces[b].R for _, b in pairs])
        cb, dis = c.classify(Ra, Rb, exact=False)
        cs, _ = c.classify(Ra, Rb, exact=True)
        for (a, b), x, y, d_ in zip(pairs, cb, cs, dis, strict=True):
            prs[(a, b)] = (int(x), int(y), float(d_))
    J = np.zeros(4)
    st = sv = bt = bv = 0.0
    types_s: dict = {}
    for (P, n1, n2), wt in zip(ids[tri], w[tri], strict=True):
        trip = [(min(P, n1), max(P, n1)), (min(P, n2), max(P, n2)), (min(n1, n2), max(n1, n2))]
        cbx = [prs[t][0] for t in trip]
        csx = [prs[t][1] for t in trip]
        J[sum(1 for x in cbx if x >= 0)] += wt
        sb = xtal.sigma_of_code(cbx)
        ss = xtal.sigma_of_code(csx)
        # the product rule is tested on lines of three CSL boundaries (Sigma > 1): a same-orientation boundary
        # (Sigma 1) is no special boundary, J0..J3 do not count it, and the line then joins two orientations only
        if (sb > 1).all():
            bt += wt
            if not xtal.product_rule_ok(tuple(int(x) for x in sb)):
                bv += wt
        if (ss > 1).all():
            st += wt
            key = "-".join(str(int(x)) for x in sorted(ss))
            types_s[key] = types_s.get(key, 0.0) + wt
            if not xtal.product_rule_ok(tuple(int(x) for x in ss)):
                sv += wt
    out = dict(n_lines=float(w.sum()), J0=J[0], J1=J[1], J2=J[2], J3=J[3],
               strict_testable=st, strict_violating=sv, brandon_testable=bt,
               brandon_violating=bv, types_strict=types_s)
    if len(tri) < len(ids):
        out["n_multi"] = float(w[deg > 3].sum())    # lines where >= 4 grains meet: counted, not binned in J0..J3
    return out


# ---------------------------------------------------------------------------
# independent audit of the finished geometry
# ---------------------------------------------------------------------------
def creation_thickness(eng) -> dict:
    """m_min as ENFORCED: every piece has >= m_min cut-plane layers along the normal of the
    plane that created it, at creation (recorded per split).  A later OBLIQUE cut of a piece
    can reduce its extent along an older plane normal (a wedge tip); that final-geometry
    quantity is reported separately (``min_coherent_slab_layers``, area share below m_min,
    and the thin-tip diagnostic) and is what the optional wedge rule R1 limits."""
    ext = [s["min_extent_layers"] for s in eng.splits if "min_extent_layers" in s]
    return dict(creation_min_extent_layers=(min(ext) if ext else float("nan")),
                n_creation_below_mmin=int(sum(1 for x in ext if x < eng.P.m_min - 1e-6)))


def audit(eng: TwinEngine) -> dict:
    """Re-measure the gate quantities from the final pieces/contacts."""
    fcc = eng.fcc
    d = fcc.d111
    n_coh = n_reg_fail = 0
    min_layers = float("inf")
    coh_area = below_area = 0.0
    # Thickness of a slab is a property of its CRYSTAL DOMAIN: pieces joined by perfect contacts (a periodic
    # box face) are one crystal, so a corner fragment 0.5 layer thick is a part of a periodic domain, not a
    # thin slab.  Without perfect contacts every piece is its own domain (the per-piece extent, unchanged).
    label, off = eng.crystal_domains()
    members: dict[int, list[int]] = {}
    for pid in sorted(eng.pieces):
        members.setdefault(label[pid], []).append(pid)
    width: dict = {}

    def domain_layers(pid, n):
        key = (label[pid], tuple(np.round(n, 9)))
        if key not in width:
            width[key] = eng.domain_extent(members[label[pid]], off, n) / d
        return width[key]

    for c in eng.contacts.values():
        if not (c.s3 and xtal.plane_dev_from_111_deg(eng.pieces[c.a].R, c.n) <= xtal.COHERENT_TOL_DEG
                and xtal.plane_dev_from_111_deg(eng.pieces[c.b].R, c.n) <= xtal.COHERENT_TOL_DEG):
            continue
        n_coh += 1
        pa, pb = eng.pieces[c.a], eng.pieces[c.b]
        q = float(np.mean(c.poly @ c.n))
        ok = True
        for piece, qq in ((pa, q), (pb, q - float(c.n @ c.s))):
            e = (qq - float(c.n @ piece.c)) / d - 0.5
            ok &= abs(e - np.round(e)) * d <= 1e-6
        if not ok or mirror_side(fcc, pa.R, pa.c, pb.R, pb.c + c.s, c.n, q) == 0:
            n_reg_fail += 1
        side = min(domain_layers(c.a, c.n), domain_layers(c.b, c.n))
        min_layers = min(min_layers, side)
        coh_area += c.area
        if side < eng.P.m_min - 1e-6:
            below_area += c.area
    seps = eng.domain_separations()
    classes = {"perfect": 0, "inherited": 0, "new_misfit": 0}
    area = {"perfect": 0.0, "inherited": 0.0, "new_misfit": 0.0}
    xs = xtal.pair_flags
    for c in eng.contacts.values():
        pa, pb = eng.pieces[c.a], eng.pieces[c.b]
        if xs(pa.R[None], pb.R[None])[2][0]:
            k = eng.identity_class(pa, pb, c)
            classes[k] += 1
            area[k] += c.area
    # closure
    vsum: dict = {}
    for p in eng.pieces.values():
        vsum[p.trd] = vsum.get(p.trd, 0.0) + p.vol
    env_vol = {e.idx: e.volume for e in eng.envs}
    vol_err = max(abs(vsum[i] - env_vol[i]) / env_vol[i] for i in env_vol)
    box_err = abs(sum(vsum.values()) - float(np.prod(eng.L))) / float(np.prod(eng.L))
    sa = dict.fromkeys(eng.pieces, 0.0)
    for c in eng.contacts.values():
        sa[c.a] += c.area
        sa[c.b] += c.area
    area_err = 0.0
    for pid, p in eng.pieces.items():
        h = ConvexHull(p.verts)
        area_err = max(area_err, abs(sa[pid] - h.area) / h.area)
    A, Ac, A9 = eng.recompute_areas()
    return dict(
        n_coherent_contacts=n_coh, n_registry_failures=n_reg_fail,
        **creation_thickness(eng),
        min_coherent_slab_layers=(min_layers if n_coh else float("nan")),
        coherent_area_share_below_mmin_layers=(below_area / coh_area if coh_area else 0.0),
        n_lamella_separations=len(seps), min_mirror_separation=(min(seps) if seps else -1),
        n_separation_below_smin=int(sum(1 for s in seps if s < eng.P.s_min)),
        identity_contacts=classes, identity_area_A2=area,
        n_new_misfit_contacts=classes["new_misfit"],
        max_trd_volume_closure_rel=float(vol_err), box_volume_closure_rel=float(box_err),
        max_piece_area_closure_rel=float(area_err),
        total_area_bookkeeping_err_rel=abs(A - eng.A_tot) / A,
        coherent_area_bookkeeping_err_rel=abs(Ac - eng.A_coh) / max(Ac, 1.0))


def capacity_check(S_V: float, p) -> dict:
    """f3_max ~ 1/(1 + x/eta), x = S_V * lambda_min, eta = ``p.capacity_eta``
    (config ``twins.capacity_eta``; default ``params.ETA_CAPACITY``)."""
    eta = float(getattr(p, "capacity_eta", ETA_CAPACITY))
    lam = p.m_min * xtal.Fcc(p.a).d111
    x = S_V * lam
    f3_max = 1.0 / (1.0 + x / eta)
    warn = (p.f3_target is not None) and (p.f3_target > f3_max)
    return dict(capacity_S_V_per_A=float(S_V), capacity_lambda_min_A=float(lam),
                capacity_x=float(x), capacity_eta=eta, capacity_f3_max_est=float(f3_max),
                capacity_warning=bool(warn))


__all__ = ["selfjoin_fields", "composition", "triple_lines", "junction_stats", "audit",
           "capacity_check", "selfjoin_level"]
