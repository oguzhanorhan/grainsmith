"""Local chord ("wedge") rule R1 and the thin-tip diagnostic (exact polytope engine).

Physical content.  A coherent twin plane is a perfect {111} interface only where the
lamella on both sides is at least ``lambda_min = m_min d111`` thick; where a lamella
tapers to a wedge against the envelope (a random HAGB with a core of half-width
``delta``) or against an internal twin plane that crosses it (core ``delta_int``), the thin
tip lies inside a boundary core anyway.  Define the chord c(p) of an adjacent piece at a
point p of a coherent plane as the distance to the first exit through any other face of the
piece along the inward plane normal.  A point is a *sliver* if c(p) < lambda_min and p is
farther than ``delta`` from the envelope surface (and, when the capping face is an internal
twin plane, farther than ``delta_int`` from that plane).

* ``thin_area``    : area with c(p) < lambda_min anywhere (the thin-tip area; ALWAYS
                     reported as a diagnostic);
* ``sliver_area``  : thin area that is not exempt by the delta rules (what R1 limits).
R1 (``twins.wedge_rule.enabled``, default OFF) accepts a split iff every coherent contact
side it creates has sliver area <= ``sliver_atoms * (sqrt(3)/2) d_nn^2`` (one atom of a
{111} layer).  Everything is exact convex-polygon clipping:
``{p in P : chord(p) >= lam} = P cap {f.n.x <= f.b - lam (f.n.n_in) for every face f of the
piece with f.n.n_in > 0}``.

Sliver areas are AREAS OF A UNION.  The sliver set of one side is the union over the cap
faces f of the convex polygons ``Q_f = {p : chord to f < lam, p outside the exempt bands}``
and the sliver set of a contact is the union of the two sides' sets (side B shifted into the
frame of side A by ``x_a = y_b + s``).  Neighbouring cap faces (a wedge tip bounded by two
planes) and the two sides of a contact overlap, so a sum would count such a region more than
once and could exceed the contact area; ``union_area`` is exact (a convex polygon minus a
convex polygon is a disjoint union of convex pieces) and satisfies
``sliver <= thin <= area`` for every side and every contact.
"""
from __future__ import annotations

import numpy as np

from grainsmith.tessellation.twins.polytope import EPS_GEOM, poly_area, split_polygon

LAM_TOL = 1e-6      # A: chord >= lam - tol counts as thick (a minimum lamella has chord == lam)


def _clip(P, hs):
    """Clip a convex planar polygon by half-spaces n.x <= q; None if empty."""
    for n, q in hs:
        if P is None:
            return None
        P, _ = split_polygon(P, n, q)
    return P


def thick_halfspaces(faces, n_in, lam):
    return [(f.n, f.b - (lam - LAM_TOL) * float(f.n @ n_in)) for f in faces
            if float(f.n @ n_in) > 1e-9]


def _is_env_face(f, env_faces) -> bool:
    return any(abs(float(f.n @ e.n) - 1.0) < 1e-9 and abs(f.b - e.b) < 1e-6
               for e in env_faces)


def _edge_halfspaces(P):
    """Half-spaces ``t.x <= q`` (t unit, in the plane of P) whose intersection with the plane
    of the convex polygon ``P`` is P, up to the corners at skipped short edges (below).

    ``[]`` means "covers nothing" (``union_pieces`` ignores it) and is returned when P cannot
    be described by half-spaces at the resolution of the module:

    * P is no more than a line segment: its width (area / diameter) is at most EPS_GEOM, the
      thickness below which ``split_polygon`` cannot tell a point from the plane of a cut;
      ``area <= EPS_GEOM * d_max`` with ``d_max`` the largest vertex distance from ``P[0]``
      (>= diameter / 2).  This includes the exactly collinear polygon, whose ``s / |s|`` is
      round-off (1e-15) pointing anywhere and whose centroid lies ON every edge, so that the
      side of each half-space would be a coin flip;
    * fewer than three edges are longer than EPS_GEOM (edges <= EPS_GEOM have no reliable
      direction and are skipped): one or two half-spaces are an unbounded half-plane or wedge
      that would erase area from every later polygon.

    Any other polygon keeps its half-spaces.  A skipped short edge can only enlarge the region
    (it never cuts P), by a triangle of width <= EPS_GEOM on that edge: an excess area of
    O(EPS_GEOM x length of the triangle), the length being O(diameter of P) unless P is almost
    exactly EPS_GEOM wide, then at most the extent of the polygons united (~1e-9 x 400 A)."""
    if len(P) < 3:
        return []
    s = np.cross(P[1:-1] - P[0], P[2:] - P[0]).sum(axis=0)
    ns = float(np.linalg.norm(s))                       # = 2 area for a planar polygon
    d_max = float(np.linalg.norm(P - P[0], axis=1).max())
    if ns <= 2.0 * EPS_GEOM * d_max:
        return []
    nrm = s / ns
    cen = P.mean(axis=0)
    hs = []
    for i in range(len(P)):
        t = np.cross(P[(i + 1) % len(P)] - P[i], nrm)
        lt = float(np.linalg.norm(t))
        if lt <= EPS_GEOM:
            continue
        t = t / lt
        q = float(t @ P[i])
        if float(t @ cen) > q:
            t, q = -t, -q
        hs.append((t, q))
    return hs if len(hs) >= 3 else []


def _minus_convex(P, hs):
    """Convex polygon ``P`` minus the convex set U = cap_k H_k, H_k = {t_k.x <= q_k}, as a
    list of pairwise disjoint convex polygons: the k-th one is
    ``P cap H_1 .. H_{k-1} cap (not H_k)``."""
    out, rest = [], P
    for t, q in hs:
        inside, outside = split_polygon(rest, t, q)
        if outside is not None:
            out.append(outside)
        if inside is None:
            return out
        rest = inside
    return out


def union_pieces(polys) -> list:
    """Pairwise disjoint convex polygons whose union is the union of the coplanar convex
    polygons ``polys`` (None entries ignored)."""
    pieces: list = []
    covered: list = []
    for P in polys:
        if P is None or len(P) < 3:
            continue
        new = [P]
        for hs in covered:
            new = [r for q in new for r in _minus_convex(q, hs)]
            if not new:
                break
        pieces.extend(new)
        hs = _edge_halfspaces(P)
        if hs:                       # a degenerate polygon (no half-spaces) covers nothing
            covered.append(hs)
    return pieces


def union_area(polys) -> float:
    """Exact area of the union of coplanar convex polygons (A^2)."""
    return float(sum(poly_area(q) for q in union_pieces(polys)))


def side_areas(poly, faces, env_faces, n_in, lam, delta, d_int) -> dict:
    """Thin and sliver area of one side of a coherent contact.

    ``sliver`` is the area of the UNION of the per-cap-face polygons, which are also
    returned as ``sliver_polys`` (in the frame of ``poly``)."""
    caps = [f for f in faces if float(f.n @ n_in) > 1e-9]
    T = _clip(poly, thick_halfspaces(caps, n_in, lam))
    Dp = _clip(poly, [(e.n, e.b - delta) for e in env_faces])
    A = poly_area(poly)
    aT = poly_area(T) if T is not None else 0.0
    qs = []
    if Dp is not None:
        for f in caps:
            dn = float(f.n @ n_in)
            hs = [(-f.n, -(f.b - (lam - LAM_TOL) * dn))]
            if not _is_env_face(f, env_faces):
                hs.append((f.n, f.b - d_int))
            Q = _clip(Dp, hs)
            if Q is not None:
                qs.append(Q)
    return dict(A=A, thin=A - aT, sliver=union_area(qs), sliver_polys=qs)


def rule_numbers(eng):
    """(lam, delta, d_int, a_tol) of the engine's wedge parameters (A, A, A, A^2)."""
    P, d = eng.P, eng.fcc.d111
    lam = (P.wedge.lam_layers if P.wedge.lam_layers is not None else P.m_min) * d
    d_int = P.wedge.delta_int if P.wedge.delta_int is not None else d
    return lam, P.wedge.delta, d_int, P.wedge.sliver_atoms * eng.fcc.atom_area_111


def contact_sides(eng, c, pa, pb, lam, delta, d_int) -> dict:
    envA = eng.envs[pa.trd].faces
    envB = eng.envs[pb.trd].faces
    polyA, polyB = c.poly, c.poly - c.s[None, :]
    sa = side_areas(polyA, pa.faces, envA, -c.n, lam, delta, d_int)
    sb = side_areas(polyB, pb.faces, envB, +c.n, lam, delta, d_int)
    hsA = thick_halfspaces(pa.faces, -c.n, lam)
    hsB = [(n_, q_ + float(n_ @ c.s)) for n_, q_ in thick_halfspaces(pb.faces, c.n, lam)]
    both = _clip(polyA, hsA + hsB)
    A = poly_area(polyA)
    a_both = poly_area(both) if both is not None else 0.0
    # the sliver set of the contact: union of both sides' sets in the frame of side A
    # (x_a = y_b + s); a sum would count their overlap twice
    sliver_union = union_area(sa["sliver_polys"]
                              + [q + c.s[None, :] for q in sb["sliver_polys"]])
    return dict(A=A, thin_a=sa["thin"], thin_b=sb["thin"], sliver_a=sa["sliver"],
                sliver_b=sb["sliver"], thin_union=A - a_both, sliver_union=sliver_union)


def plan_sliver(eng, plan) -> float:
    """Largest sliver area over the coherent contact sides created by ``plan``.

    BOTH sides of every coherent contact the plan adds count.  A contact of a new piece N
    with an EXISTING piece b can be coherent for the first time (the formerly incoherent
    (X, b) contact whose part N now makes coherent): b's side of it was never examined,
    although it is as new as the contact and a thin tip of b is what the rule limits as much
    as one of N.  Where the contact merely continues an already-coherent contact of X, b's
    side is a sub-polygon of a side that passed when that contact was created (b's faces are
    unchanged), so it cannot fail now and the decision is the same as before."""
    lam, delta, d_int, _ = rule_numbers(eng)
    new = {p.pid: p for p in plan.pieces}

    def look(pid):
        return new[pid] if pid in new else eng.pieces[pid]
    worst = 0.0
    for c in plan.added:
        if not c.coh:
            continue
        if c.a not in new and c.b not in new:
            continue
        r = contact_sides(eng, c, look(c.a), look(c.b), lam, delta, d_int)
        worst = max(worst, r["sliver_a"], r["sliver_b"])
    return worst


def wedge_ok(eng, plan) -> bool:
    return plan_sliver(eng, plan) <= rule_numbers(eng)[3]


def thin_tip_report(eng, delta: float | None = None) -> dict:
    """Thin-tip diagnostic over all coherent contacts of a finished microstructure.

    ``delta`` defaults to the engine's wedge ``delta``.  Returns areas (A^2) and shares of
    the coherent area."""
    lam, d0, d_int, a_tol = rule_numbers(eng)
    delta = d0 if delta is None else delta
    A = th = sl = mx = 0.0
    nc = 0
    for c in eng.contacts.values():
        if not c.coh:
            continue
        r = contact_sides(eng, c, eng.pieces[c.a], eng.pieces[c.b], lam, delta, d_int)
        A += r["A"]
        th += r["thin_union"]
        sl += r["sliver_union"]
        mx = max(mx, r["sliver_a"], r["sliver_b"])
        nc += 1
    return dict(coherent_area=A, thin_area=th, sliver_area=sl,
                thin_tip_share=th / A if A else float("nan"),
                sliver_share=sl / A if A else float("nan"),
                max_side_sliver_A2=mx, n_coherent_contacts=nc, lam=lam, delta=delta,
                delta_int=d_int, a_tol=a_tol)


__all__ = ["plan_sliver", "wedge_ok", "thin_tip_report", "rule_numbers", "union_area"]
