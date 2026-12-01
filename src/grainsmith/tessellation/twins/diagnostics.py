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
  Sigma_c).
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
Source: CPC-revision self-join atomistic study (selfjoin_atoms.csv, experiment 'shell':
mean over random face orientation, eps direction and plane offset; 0.85 d_nn cutoff, Cu).
Used only for the PREDICTED deleted-atom fraction ``selfjoin_f_del_pred``."""


def dhat(r):
    return np.interp(r, np.r_[0.0, DHAT_R], np.r_[0.0, DHAT_D])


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
        selfjoin_f_del_pred=float((area * dhat(e / d_nn)).sum() / (V * rho)),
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
    ent = {pid: [] for pid in eng.pieces}
    for cid in sorted(eng.contacts):
        c = eng.contacts[cid]
        k = _shift_key(c.s, L)
        ent[c.a].append((c.poly, (c.b, k), cid))
        ent[c.b].append((c.poly - c.s, (c.a, tuple(-v for v in k)), cid))
    return ent


def _views_of_piece(pid, entries, tol_perp=1e-5, tol_len=1e-5):
    """Surface segments of piece ``pid`` where two different neighbour identities meet."""
    A0, A1, own = [], [], []
    for ei, (poly, _key, _cid) in enumerate(entries):
        P = np.asarray(poly)
        A0.append(P)
        A1.append(np.roll(P, -1, axis=0))
        own.extend([ei] * len(P))
    if not A0:
        return []
    A0 = np.vstack(A0)
    A1 = np.vstack(A1)
    own = np.array(own)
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


def triple_lines(eng: TwinEngine) -> dict:
    """All triple lines of the polyhedral microstructure.  A line is seen once from each of
    its three grains, so each merged view carries weight 1/3."""
    ent = _piece_surface_entries(eng)
    views = []
    for pid, e in ent.items():
        views.extend(_views_of_piece(pid, e))
    groups: dict = {}
    for (pid, ka, kb, p0, p1) in views:
        groups.setdefault((pid, frozenset((ka, kb))), []).append((p0, p1))
    rows = []
    for (pid, pair), segs in groups.items():
        nlines, length = _merge_segments(segs)
        k = sorted(pair)
        rows.append((pid, k[0][0], k[1][0], nlines, length))
    arr = np.array(rows, dtype=float) if rows else np.zeros((0, 5))
    n_views = int(arr[:, 3].sum()) if len(arr) else 0
    return dict(ids=arr[:, :3].astype(int), nlines_view=arr[:, 3].astype(int),
                length_view=arr[:, 4], n_views=n_views, n_lines=n_views / 3.0)


def junction_stats(eng: TwinEngine, tl: dict) -> dict:
    """J0..J3 (number of Brandon-CSL-special boundaries at a line, full Sigma<=29 table) and
    the CSL product rule for lines whose three boundaries are all strict CSL."""
    c = xtal.classifier()
    ids = tl["ids"]
    w = tl["nlines_view"] / 3.0
    if len(ids) == 0:
        return dict(n_lines=0.0, J0=0.0, J1=0.0, J2=0.0, J3=0.0, strict_testable=0.0,
                    strict_violating=0.0, brandon_testable=0.0, brandon_violating=0.0)
    prs: dict = {}
    pairs = set()
    for P, n1, n2 in ids:
        pairs.update([(min(P, n1), max(P, n1)), (min(P, n2), max(P, n2)),
                      (min(n1, n2), max(n1, n2))])
    pairs = sorted(pairs)
    Ra = np.array([eng.pieces[a].R for a, _ in pairs])
    Rb = np.array([eng.pieces[b].R for _, b in pairs])
    cb, dis = c.classify(Ra, Rb, exact=False)
    cs, _ = c.classify(Ra, Rb, exact=True)
    for (a, b), x, y, d_ in zip(pairs, cb, cs, dis, strict=True):
        prs[(a, b)] = (int(x), int(y), float(d_))
    J = np.zeros(4)
    st = sv = bt = bv = 0.0
    types_s: dict = {}
    for (P, n1, n2), wt in zip(ids, w, strict=True):
        trip = [(min(P, n1), max(P, n1)), (min(P, n2), max(P, n2)), (min(n1, n2), max(n1, n2))]
        cbx = [prs[t][0] for t in trip]
        csx = [prs[t][1] for t in trip]
        J[sum(1 for x in cbx if x >= 0)] += wt
        sb = xtal.sigma_of_code(cbx)
        ss = xtal.sigma_of_code(csx)
        if (sb > 0).all():
            bt += wt
            if not xtal.product_rule_ok(tuple(int(x) for x in sb)):
                bv += wt
        if (ss > 0).all():
            st += wt
            key = "-".join(str(int(x)) for x in sorted(ss))
            types_s[key] = types_s.get(key, 0.0) + wt
            if not xtal.product_rule_ok(tuple(int(x) for x in ss)):
                sv += wt
    return dict(n_lines=float(w.sum()), J0=J[0], J1=J[1], J2=J[2], J3=J[3],
                strict_testable=st, strict_violating=sv, brandon_testable=bt,
                brandon_violating=bv, types_strict=types_s)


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
        lo_a, hi_a = pa.extent(c.n)
        lo_b, hi_b = pb.extent(c.n)
        side = min((hi_a - lo_a) / d, (hi_b - lo_b) / d)
        min_layers = min(min_layers, side)
        coh_area += c.area
        if side < eng.P.m_min - 1e-6:
            below_area += c.area
    seps = []
    for pid in eng.pieces:
        seps.extend(eng.piece_separations(eng._plane_records(pid, None, set(), [])))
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
