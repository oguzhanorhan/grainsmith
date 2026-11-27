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
"""
from __future__ import annotations

import numpy as np

from grainsmith.tessellation.twins.polytope import poly_area, split_polygon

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


def side_areas(poly, faces, env_faces, n_in, lam, delta, d_int) -> dict:
    """Thin and sliver area of one side of a coherent contact."""
    caps = [f for f in faces if float(f.n @ n_in) > 1e-9]
    T = _clip(poly, thick_halfspaces(caps, n_in, lam))
    Dp = _clip(poly, [(e.n, e.b - delta) for e in env_faces])
    A = poly_area(poly)
    aT = poly_area(T) if T is not None else 0.0
    sl = 0.0
    if Dp is not None:
        for f in caps:
            dn = float(f.n @ n_in)
            hs = [(-f.n, -(f.b - (lam - LAM_TOL) * dn))]
            if not _is_env_face(f, env_faces):
                hs.append((f.n, f.b - d_int))
            Q = _clip(Dp, hs)
            if Q is not None:
                sl += poly_area(Q)
    return dict(A=A, thin=A - aT, sliver=sl)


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
    return dict(A=A, thin_a=sa["thin"], thin_b=sb["thin"], sliver_a=sa["sliver"],
                sliver_b=sb["sliver"], thin_union=A - a_both,
                sliver_union=sa["sliver"] + sb["sliver"])


def plan_sliver(eng, plan) -> float:
    """Largest sliver area over the coherent contact sides created by ``plan``."""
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
        worst = max(worst, r["sliver_a"] if c.a in new else 0.0,
                    r["sliver_b"] if c.b in new else 0.0)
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


__all__ = ["plan_sliver", "wedge_ok", "thin_tip_report", "rule_numbers"]
